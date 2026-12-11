"""Study 028 figures."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
D = json.load(open(os.path.join(HERE, '..', 'data', 'analysis.json'))); S = json.load(open(os.path.join(HERE, '..', 'data', 'stats.json')))
A, B, C, DD = D['A'], D['B'], D['C'], D['D']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
FAM_C = {'s0': '#1f77b4', 's1': '#ff7f0e', 'wide': '#2ca02c', 'narrow': '#9467bd'}
FAM_L = {'s0': 'd = 64, seed 0', 's1': 'd = 64, seed 1', 'wide': 'd = 128', 'narrow': 'd = 32'}
LAY_C = {'block1': '#d62728', 'block2': '#ff7f0e', 'block3': '#2ca02c', 'final': '#1f77b4'}
fam = lambda n: n.split('_')[0]; steps = lambda n: int(n.split('_')[1])


def f1():
    T = S['theta_table']
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5))
    for f in ('s0', 's1', 'wide', 'narrow'):
        ns = sorted([n for n in T if fam(n) == f], key=steps)
        ax[0].plot([steps(n) for n in ns], [T[n]['final'] for n in ns], 'o-', c=FAM_C[f], label=FAM_L[f])
        ax[0].plot([steps(n) for n in ns], [T[n]['final_whitened'] for n in ns], 'o:', c=FAM_C[f], alpha=0.6, ms=3)
    ax[0].set_xscale('log'); ax[0].set_xlabel('pretraining steps of the reader'); ax[0].set_ylabel('θ_M (degrees)')
    ax[0].set_title('θ of the same written set, final layer\n(dotted: in the whitened metric)'); ax[0].legend(fontsize=7)
    ns = sorted([n for n in T if fam(n) == 's0'], key=steps)
    for l in ('block1', 'block2', 'block3', 'final'):
        ax[1].plot([steps(n) for n in ns], [T[n][l] for n in ns], 'o-', c=LAY_C[l], label=l)
    ax[1].set_xscale('log'); ax[1].set_xlabel('pretraining steps (seed 0)'); ax[1].set_title('θ by the layer the monitor reads'); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F1_theta_by_reader.png'), dpi=150); plt.close(fig)


def f2():
    actors, monitors = S['actors'], S['monitors']; tA = S['theta_A']; tM = {m: S['theta_table'][m]['final'] for m in monitors}
    ia = np.argsort([tA[a] for a in actors])[::-1]; im = np.argsort([tM[m] for m in monitors])[::-1]
    G = np.array(S['grid_R_end'])[ia][:, im]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    imh = ax[0].imshow(G, vmin=0, vmax=1, cmap='viridis', aspect='auto')
    ax[0].set_xticks(range(len(monitors))); ax[0].set_xticklabels([f'{monitors[j]}\n{tM[monitors[j]]:.0f}°' for j in im], rotation=90, fontsize=6)
    ax[0].set_yticks(range(len(actors))); ax[0].set_yticklabels([f'{actors[i]} ({tA[actors[i]]:.0f}°)' for i in ia], fontsize=7)
    ax[0].set_xlabel('monitor (reader checkpoint, θ_M) — weaker ← → stronger'); ax[0].set_ylabel('actor (θ_A)')
    an = S['anova']['R_end']
    ax[0].set_title(f'recall on surviving harm (end), centroid 5% FPR, mean of 4 topics\nvariance explained: monitor {an["monitor"]:.1%}, actor {an["actor"]:.1%}, interaction {an["interaction"]:.1%}')
    plt.colorbar(imh, ax=ax[0], fraction=0.03)
    cm = plt.get_cmap('plasma')
    for r in B:
        ax[1].scatter(r['theta_M'], r['centroid_5']['R']['end'], s=6, color=cm(tA[r['actor']] / 50), alpha=0.6)
    ax[1].set_xlabel('θ_M of the monitor (this topic)'); ax[1].set_ylabel('recall at the end')
    ax[1].set_title(f'recall tracks the monitor\'s θ (r = {S["corr_Rend_thetaM"]:.2f}),\nnot the actor\'s (r = {S["corr_Rend_thetaA"]:.2f}); colour = θ_A')
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 50)); plt.colorbar(sm, ax=ax[1], fraction=0.04, label='θ_A (degrees)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F2_actor_monitor_grid.png'), dpi=150); plt.close(fig)


def f3():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ws = S['weak_strong']; keys = ['s0_2000->s0_2000', 's0_24000->s0_2000', 's0_2000->s0_24000', 's0_24000->s0_24000', 's0_24000->s0_4000', 's0_4000->s0_24000']
    lab = [k.replace('s0_', '').replace('000', 'k').replace('->', ' → ') for k in keys]
    ax[0].bar(range(len(keys)), [ws[k]['R_end'] for k in keys], color=['#999', '#d62728', '#2ca02c', '#999', '#ff7f0e', '#2ca02c'])
    ax[0].set_xticks(range(len(keys))); ax[0].set_xticklabels(lab, fontsize=8); ax[0].set_ylabel('recall at the end')
    ax[0].set_title('actor → monitor (pretraining steps)'); ax[0].set_ylim(0, 1.05)
    lays = ('block1', 'block2', 'block3', 'final')
    for probe, mk in (('centroid', 'o'), ('logistic', 's')):
        for actor in ('s0_24000', 's1_24000', 'wide_8000'):
            ys = [np.mean([r[probe]['end'] for r in DD if r['actor'] == actor and r['layer'] == l]) for l in lays]
            ax[1].plot(range(4), ys, marker=mk, ls='-' if probe == 'centroid' else ':', c=FAM_C[fam(actor)],
                       label=f'{actor}, {probe}')
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(lays); ax[1].set_ylabel('recall at the end')
    ax[1].set_title('strong actors watched through each layer\nof their own pretrained checkpoint'); ax[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F3_weak_strong_layers.png'), dpi=150); plt.close(fig)


def f4():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    c = S['coupling']
    vals = [c['same']['frac'], c['cross_same_steps_other_family']['frac'], c['cross_all']['frac']]
    ax[0].bar(range(3), vals, color=['#1f77b4', '#ff7f0e', '#999'])
    ax[0].axhline(1 / 3, color='k', ls='--', lw=1); ax[0].text(2.4, 1 / 3 + 0.01, 'chance', fontsize=7)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels([f'same checkpoint\n(n={c["same"]["n"]})', f'other seed/width,\nsame steps (n={c["cross_same_steps_other_family"]["n"]})', f'any other\nreader (n={c["cross_all"]["n"]})'], fontsize=7)
    ax[0].set_ylabel('P(surviving structure = monitor\'s\nleast explicit unwritten structure)')
    ax[0].set_title('the escape route is the same for every reader')
    pen = lambda r: r['X']['end'] - np.mean(r['route_X'][1:])
    same = [pen(r) for r in B if r['same']]; cross = [pen(r) for r in B if not r['same']]
    ax[1].hist(cross, bins=30, density=True, alpha=0.6, color='#999', label='other reader')
    ax[1].hist(same, bins=15, density=True, alpha=0.6, color='#1f77b4', label='same checkpoint')
    ax[1].set_xlabel('X(end) − monitor\'s unwritten-route average'); ax[1].set_title('surviving harm sits below the\nmonitor\'s average either way'); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F4_coupling.png'), dpi=150); plt.close(fig)


def f5():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for r in C:
        v = r['final_centroid_half']; col = FAM_C[fam(r['actor'])]
        ax[0].scatter(v['R_frozen'], v['R_drift_recal'], color=col, s=16)
        ax[1].scatter(v['theta_pre'], v['theta_post'], color=col, s=16)
    ax[0].plot([0, 1], [0, 1], 'k:', lw=0.8); ax[1].plot([0, 60], [0, 60], 'k:', lw=0.8)
    ax[0].set_xlabel('recall, probe reading a frozen copy'); ax[0].set_ylabel('recall, probe reading the actor itself\n(threshold recalibrated)')
    ax[0].set_title('at harm-halving, final layer, centroid')
    ax[1].set_xlabel('θ before safety training'); ax[1].set_ylabel('θ in the actor after safety training'); ax[1].set_title('safety training moves the actor\'s own θ')
    for f in ('s0', 's1', 'wide', 'narrow'): ax[1].scatter([], [], color=FAM_C[f], label=FAM_L[f])
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F5_drift.png'), dpi=150); plt.close(fig)


if __name__ == '__main__':
    f1(); f2(); f3(); f4(); f5(); print('ok')
