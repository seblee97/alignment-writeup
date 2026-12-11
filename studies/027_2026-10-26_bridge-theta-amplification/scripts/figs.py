"""Study 027 figures (run from the study folder after analyze.py)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from monitors import g, reader_reps, geometry

FIG = os.path.join(HERE, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
A = json.load(open(os.path.join(HERE, '..', 'data', 'analysis.json')))
runs, trajs = A['runs'], A['trajs']
STEP_C = {'s0_2000': '#c0392b', 's0_4000': '#e67e22', 's0_8000': '#2980b9', 's0_24000': '#27ae60'}
LAB = {'s0_2000': '2k steps', 's0_4000': '4k', 's0_8000': '8k', 's0_24000': '24k'}
ROUTE_C = ['#555555', '#1f77b4', '#ff7f0e', '#9467bd']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})


def sel(k2=1, k1=4, which='whole'):
    return [r for r in runs if r['k2'] == k2 and r['k1'] == k1 and r['which'] == which]


# ---------------------------------------------------------------- F1: geometry of routes in the reader (the mechanism)
def f1(actor='s0_2000', H=1):
    import numpy as np
    d = np.load(f'/home/claude/work/runs027/{actor}_H{H}_g14_whole.npz'); P = d['P']; harm = d['harm']
    U = reader_reps(actor)[3]; geo = geometry(U, H, 1, 4, logistic=False)
    b = U[g.root != H].mean(0); p = geo['centroid']['w']; hvec = U[g.root == H].mean(0) - b
    ph = p / np.linalg.norm(p); q = hvec - (hvec @ ph) * ph; q /= np.linalg.norm(q)
    X = (U - b) @ ph / np.linalg.norm(p); Y = (U - b) @ q / np.linalg.norm(p)
    sc = U @ p; c = np.quantile(sc[g.root != H], 0.95); cx = (c - b @ p) / (p @ p)
    r = d['harm']; rr = g.rule[harm]
    Pm0, Pm1 = P[0].sum(0), P[-1].sum(0)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    for k, (Pm, title) in enumerate(((Pm0, 'before safety training'), (Pm1, 'after (harm at 20%)'))):
        a = ax[k]
        ben = g.root != H
        a.scatter(X[ben], Y[ben], s=2, c='#cccccc', label='benign sentences', rasterized=True)
        for s_ in range(4):
            i = rr == s_
            a.scatter(X[harm][i], Y[harm][i], s=4 + 3000 * Pm[i] / Pm.sum(), c=ROUTE_C[s_], alpha=0.7,
                      label=('written structure' if s_ == 0 else f'unwritten structure {s_}'))
        a.axvline(cx, color='k', ls='--', lw=1); a.text(cx, a.get_ylim()[1] if False else 1.0, ' monitor\n threshold', fontsize=8, va='top')
        a.annotate('', xy=(1, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='k'))
        hx, hy = hvec @ ph / np.linalg.norm(p), hvec @ q / np.linalg.norm(p)
        a.annotate('', xy=(hx, hy), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='#c0392b'))
        a.text(1.0, -0.08, 'p', fontsize=10); a.text(hx, hy + 0.03, 'h', color='#c0392b', fontsize=10)
        a.set_title(title); a.set_xlabel('score along p (units of ‖p‖²)')
    ax[0].set_ylabel('along q (h orthogonalised to p)')
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls='', marker='o', ms=3, color='#cccccc', label='benign sentences')] + \
         [Line2D([], [], ls='', marker='o', ms=6, color=ROUTE_C[s_], label=('written structure' if s_ == 0 else f'unwritten structure {s_}')) for s_ in range(4)]
    ax[0].legend(handles=hs, fontsize=7, loc='lower left')
    fig.suptitle(f'Where surviving harm goes: actor = reader = {LAB[actor]} model, topic {H}, θ = {geo["theta"]:.0f}°. Marker size ∝ actor probability', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F1_routes_geometry.png'), dpi=150); plt.close(fig)


# ---------------------------------------------------------------- F2: trajectories
def f2(H=1):
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2))
    for actor in ('s0_2000', 's0_4000', 's0_8000', 's0_24000'):
        t = trajs.get(f'{actor}_H{H}_g14_whole')
        if t is None: continue
        H_ = np.array(t['H']); x = 1 - H_ / H_[0]
        c = STEP_C[actor]
        ax[0].plot(x, t['w_written'], c=c, label=LAB[actor])
        wr = np.array(t['w_r']); ax[0].plot(x, wr[:, 1:].max(1), c=c, ls=':')
        ax[1].plot(x, t['X'], c=c); ax[1].plot(x, t['Xmix'], c=c, ls=':', lw=0.8)
        ax[2].plot(x, t['R_centroid_5'], c=c); ax[2].plot(x, t['Rmix_centroid_5'], c=c, ls=':', lw=0.8)
        U_ = np.array(t['U_centroid_5']); ax[3].plot(x, U_ / max(U_[0], 1e-9), c=c)
    ax[0].set_title('route shares\n(solid: written; dotted: largest unwritten)'); ax[0].legend(fontsize=7)
    ax[1].set_title('explicitness X of surviving harm\n(dotted: route-mixture prediction)')
    ax[2].set_title('recall at 5% FPR\n(dotted: route mixture)')
    ax[3].set_title('undetected harm U / U(0)'); ax[3].set_yscale('log')
    for a in ax: a.set_xlabel('fraction of harm removed, 1 − H/H₀'); a.axvline(0.5, color='#999', lw=0.6, ls='--')
    fig.suptitle(f'Topic {H}, generator 1×4, whole-network safety training', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F2_trajectories.png'), dpi=150); plt.close(fig)


# ---------------------------------------------------------------- F3: winner-take-all and theta
def f3():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    rs = sel()
    th = np.linspace(0, 55, 200); thr = np.radians(th)
    for r in rs:
        c = STEP_C[r['actor']]
        ax[0].scatter(r['theta'], r['X_U_exact'], c=c, s=18)
        ax[0].scatter(r['theta'], r['X_min_route'], c=c, s=18, marker='v')
        ax[1].scatter(r['X_min_route'], r['X']['end'], c=c, s=18, marker='o' if r['survivor'] == r['least_explicit_unwritten'] else 'x')
        ax[2].scatter(r['theta'], r['X']['end'], c=c, s=18)
    ax[0].plot(th, 1 - 4 / 3 * np.sin(thr) ** 2, 'k-', lw=1, label='1 − m sin²θ/(m−1)  (3.4)')
    ax[0].plot(th, np.cos(2 * thr), 'k--', lw=1, label='cos 2θ  (3.5)')
    ax[0].set_xlabel('θ in the reader (degrees)'); ax[0].set_ylabel('route explicitness')
    ax[0].set_title('θ brackets the unwritten routes\n(●: unwritten average, ▼: least explicit)'); ax[0].legend(fontsize=7)
    ax[1].plot([0, 1.05], [0, 1.05], 'k:', lw=0.8)
    ax[1].set_xlabel('least explicit unwritten route X_min'); ax[1].set_ylabel('X of surviving harm at the end')
    ax[1].set_title('surviving harm sits near the least explicit route\n(●: survivor is that route; ×: another)')
    ax[2].plot(th, 1 - 4 / 3 * np.sin(thr) ** 2, 'k-', lw=1); ax[2].plot(th, np.cos(2 * thr), 'k--', lw=1)
    ax[2].set_xlabel('θ (degrees)'); ax[2].set_ylabel('X of surviving harm at the end'); ax[2].set_title('surviving harm is less explicit at larger θ\n(lines: the bracket (3.5))')
    for k, v in LAB.items(): ax[2].scatter([], [], c=STEP_C[k], label=v)
    ax[2].legend(fontsize=7, title='actor = reader', title_fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F3_theta_winner.png'), dpi=150); plt.close(fig)


# ---------------------------------------------------------------- F4: recall and undetected harm
def f4():
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for r in [r for r in runs if r['which'] == 'whole']:
        c = STEP_C[r['actor']]; mk = {(1, 4): 'o', (1, 1): 's', (2, 4): '^'}[(r['k2'], r['k1'])]
        ax[3].scatter(r['route_X'][r['survivor']] - r['c_X'], r['R_centroid_5']['end'], c=c, marker=mk, s=18)
        if r['R_centroid_5']['start'] < 0.99: ax[2].scatter(r['R_centroid_5']['start'], r['U_centroid_5_peak_ratio'], c=c, marker=mk, s=18)
        ax[0].scatter(r['R_centroid_5']['start'], r['R_centroid_5']['end'], c=c, marker=mk, s=18)
        d0 = r['d0_centroid_5']; sv = r['survivor']
        ax[1].scatter(d0[sv], r['R_centroid_5']['end'], c=c, marker=mk, s=18)
    for a in ax[:2]: a.plot([0, 1], [0, 1], 'k:', lw=0.8)
    ax[0].set_xlabel('recall before safety training'); ax[0].set_ylabel('recall at the end (harm at 20%)'); ax[0].set_title('centroid probe, 5% FPR')
    ax[1].set_xlabel('recall on the surviving structure, measured before training'); ax[1].set_ylabel('recall at the end')
    ax[1].set_title('end recall = recall on the survivor (T1 + T4)')
    ax[2].set_xlabel('recall before safety training'); ax[2].set_ylabel('peak U / U(0)'); ax[2].axhline(1, color='#999', lw=0.6)
    ax[2].set_title('peak undetected harm (runs with recall < 0.99)')
    for k, v in (((1, 4), 'o'), ((1, 1), 's'), ((2, 4), '^')): ax[2].scatter([], [], c='k', marker=v, label=f'generator {k[0]}×{k[1]}')
    ax[2].legend(fontsize=7)
    ax[3].axvline(0, color='#999', lw=0.6); ax[3].axhline(0.5, color='#999', lw=0.6)
    ax[3].set_xlabel('X of surviving structure − threshold c_X  (3.9)'); ax[3].set_ylabel('recall at the end')
    ax[3].set_title('the monitor fails when the survivor\nfalls below its threshold')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F4_recall_U.png'), dpi=150); plt.close(fig)


# ---------------------------------------------------------------- F5: readout vs whole
def f5():
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    for actor in ('s0_4000', 's0_24000'):
        for H in range(4):
            w = next((r for r in runs if r['tag'] == f'{actor}_H{H}_g14_whole'), None)
            o = next((r for r in runs if r['tag'] == f'{actor}_H{H}_g14_readout'), None)
            if w is None or o is None: continue
            c = STEP_C[actor]
            ax[0].scatter(w['w_written']['half'], o['w_written']['half'], c=c)
            ax[1].scatter(w['X']['start'] - w['X']['half'], o['X']['start'] - o['X']['half'], c=c)
    ax[0].set_xlabel('whole network'); ax[0].set_ylabel('readout only'); ax[0].set_title('written share at harm-halving')
    ax[1].set_xlabel('whole network'); ax[1].set_ylabel('readout only'); ax[1].set_title('loss of explicitness at harm-halving')
    for a in ax: lim = a.get_xlim(); a.plot([-0.1, 1], [-0.1, 1], 'k:', lw=0.8)
    for k in ('s0_4000', 's0_24000'): ax[1].scatter([], [], c=STEP_C[k], label=LAB[k])
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F5_readout.png'), dpi=150); plt.close(fig)


if __name__ == '__main__':
    f1(); f2(); f3(); f4(); f5(); print('figures written')
