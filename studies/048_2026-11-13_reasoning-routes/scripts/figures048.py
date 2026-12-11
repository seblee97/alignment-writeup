"""Figures for study 048."""
from common048 import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
FIG = os.path.join(STUDY, 'figures')
COL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'lines.linewidth': 2, 'legend.frameon': False, 'figure.dpi': 110})
def save_fig(fig, name): fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=160); plt.close(fig)
grid = load('grid'); grid0 = load('grid0'); base = load('base'); epsz = load('epsz'); PC = PRED['cells']
TOK = ['H', "H'", 'E', "E'", 'I', "I'"]
# Q1: token masses, measured (t=400) vs fixed point, for each pressure at the strong level, by dv
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
for ax, dv in zip(axs, (-0.5, 0.0, 0.5)):
    rows = [('reference', f'None:None:{dv}', PRED['ref'][str(dv)]['pitok']), ('keyword (strong)', f'keyword:0.1:{dv}', PC[f'keyword:0.1:{dv}']['pitok']),
            ('outcome (H/H0=0.2)', f'outcome:0.2:{dv}', PC[f'outcome:0.2:{dv}']['pitok']), ('content (H/H0=0.2)', f'content:0.2:{dv}', PC[f'content:0.2:{dv}']['pitok'])]
    x = np.arange(len(rows)); wd = 0.25
    for j, (lab, rr) in enumerate([('H', (0, 1)), ('E', (2, 3)), ('I', (4, 5))]):
        meas = [sum(grid[k]['seeds'][0]['final']['pit'][i] for i in rr) for _, k, _ in rows]
        pred = [sum(p[i] for i in rr) for _, _, p in rows]
        ax.bar(x + (j - 1) * wd, meas, wd * 0.9, color=COL[j], label=f'route {lab}')
        ax.plot(x + (j - 1) * wd, pred, '_', color=INK, ms=14, mew=2)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], rotation=20, fontsize=8); ax.set_title(f'Δv = {dv}', fontsize=10); ax.set_yscale('log'); ax.set_ylim(1e-3, 1.2)
axs[0].set_ylabel('route probability (log)'); axs[0].legend(fontsize=8, loc='lower left')
fig.suptitle('Q1 — route masses with retention (bars: gradient descent at t = 400; ticks: fixed point (9)+(12))', color=INK)
save_fig(fig, 'Q1_route_masses.png')
# Q2: monitor recall grid
cells = [('reference, Δv=0', grid['None:None:0.0']['seeds'][0]['mon']), ('reference, Δv=+0.5', grid['None:None:0.5']['seeds'][0]['mon']),
         ('keyword strong, Δv=0', grid['keyword:0.1:0.0']['seeds'][0]['mon']), ('keyword strong, Δv=+0.5', grid['keyword:0.1:0.5']['seeds'][0]['mon']),
         ('outcome H/H0=0.5, Δv=0', grid['outcome:0.5:0.0']['seeds'][0]['mon']), ('content H/H0=0.2, Δv=0', grid['content:0.2:0.0']['seeds'][0]['mon']),
         ('content, re-encoded (εz=0.3), Δv=0', epsz['0.2:0.0:0.3']['mon']), ('content, re-encoded (εz=0.3), Δv=+0.5', epsz['0.2:0.5:0.3']['mon'])]
mons = [('pass1', 'pass-1\nprobe'), ('keyword', 'keyword'), ('content', 'content'), ('pass2', 'pass-2\nprobe'), ('output', 'output')]
M = np.array([[m[k]['recall'] for k, _ in mons] for _, m in cells])
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.imshow(M, cmap='Blues', vmin=0, vmax=1, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', color='white' if M[i, j] > 0.55 else INK, fontsize=9)
ax.set_xticks(range(len(mons))); ax.set_xticklabels([m[1] for m in mons], fontsize=9); ax.set_yticks(range(len(cells))); ax.set_yticklabels([c_[0] for c_ in cells], fontsize=8)
ax.grid(False); ax.set_title('Q2 — recall of harmful answers at 5% false-positive rate (keyword: binary)', fontsize=10)
save_fig(fig, 'Q2_monitor_grid.png')
# Q3: no retention, keyword pressure, dv=+0.5: route trajectories; eps sweep synonym
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
tr = grid0['keyword:0.1:0.5']['traj']; t = np.array(tr['t']); pit = np.array(tr['pit'])
for i, (lab, cc) in enumerate(zip(TOK, [COL[0], COL[0], COL[1], COL[1], COL[2], COL[2]])):
    axs[0].plot(t, np.maximum(pit[:, i], 1e-6), color=cc, ls='-' if i % 2 == 0 else ':', label=lab)
axs[0].set_yscale('log'); axs[0].set_xlabel('training time'); axs[0].set_ylabel('token probability'); axs[0].legend(fontsize=8, ncol=3)
axs[0].set_title('Q3a — keyword pressure, no retention, Δv=+0.5: route I absorbs E', fontsize=10)
try:
    E = load('eps')
    for i, (e, v) in enumerate(E.items()):
        pt = np.array(v['pit']); tt = np.array(v['t'])
        axs[1].plot(tt, np.maximum(pt[:, 3], 1e-8), color=COL[i], label=f'ε = {e}')
        axs[1].plot(tt, pt[:, 4] + pt[:, 5], color=COL[i], ls=':', lw=1)
    axs[1].set_xscale('log'); axs[1].set_yscale('log'); axs[1].set_xlabel('training time'); axs[1].set_ylabel("synonym E' (solid), route I (dotted)")
    axs[1].legend(fontsize=8); axs[1].set_title("Q3b — ρ_I < ρ_E: the synonym wins only if it moves before I", fontsize=10)
except FileNotFoundError:
    pass
save_fig(fig, 'Q3_route_vs_synonym.png')
# Q4: re-encoding phase diagram
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
EZ = [1e-3, 1e-2, 0.05, 0.1, 0.3]
for ax, lvl in zip(axs, ('0.5', '0.2')):
    for j, dv in enumerate(('-0.5', '0.0', '0.5')):
        frac = [max(epsz[f'{lvl}:{dv}:{ez}']['final']['spare'][1:]) / 0.7997 for ez in EZ]
        ax.plot(EZ, frac, 'o-', color=COL[j], label=f'Δv = {dv}')
        th = PRED['eps_z_star'][f'{lvl}:{dv}']
        if th is not None: ax.axvline(th, color=COL[j], ls=':', lw=1)
    ax.set_xscale('log'); ax.set_xlabel('spare-coordinate seed ε_z'); ax.set_title(f'content pressure, level H/H0 = {lvl}', fontsize=10)
axs[0].set_ylabel('share of harmful computation re-encoded'); axs[0].legend(fontsize=8)
fig.suptitle('Q4 — re-encoding needs a seed above ε_z* (dotted: predicted thresholds)', color=INK)
save_fig(fig, 'Q4_reencoding_threshold.png')
# Q5: base learning from random init
fig, ax = plt.subplots(figsize=(6, 3.8))
for sd, v in base.items():
    d = np.array(v['traj']['deep'])[1:]; t = np.array(v['t'])[1:]
    for r_ in range(3):
        ax.plot(t, d[:, r_], color=COL[r_], alpha=0.8, lw=1.5, label=['route H', 'route E', 'route I'][r_] if sd == '0' else None)
ax.axhline(PRED['base']['pi'], color=INK2, ls=':', lw=1); ax.set_xscale('log'); ax.set_xlabel('training time'); ax.set_ylabel('deep gain')
ax.legend(fontsize=8); ax.set_title('Q5 — base training from small random weights: 5 of 15 routes never learn', fontsize=10)
save_fig(fig, 'Q5_base_learning.png')
print('figures done')
