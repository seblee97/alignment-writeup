"""Study 030 figures -> figures/F*.png (from data/analysis.json and data/stats.json)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
A = json.load(open(os.path.join(HERE, '..', 'data', 'analysis.json'))); S = json.load(open(os.path.join(HERE, '..', 'data', 'stats.json')))
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']; GREY = '#8a8a85'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e2', 'grid.linewidth': 0.6, 'legend.frameon': False, 'figure.dpi': 130})
VARS = [v for v in ('whole', 'dpo', 'dpor', 'sft') if any(r['variant'] == v for r in A.get('obj', []))]
VNAME = dict(whole='unlikelihood', dpo='DPO (benign chosen)', dpor='DPO (refusal chosen)', sft='refusal-SFT')


def F1():
    """Objectives: survivor share, written share at halving, self-monitor recall drop, actor dtheta."""
    obj = A['obj']
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.2))
    rng = np.random.default_rng(0)
    for j, v in enumerate(VARS):
        rs = [r for r in obj if r['variant'] == v]
        x = j + rng.uniform(-0.15, 0.15, len(rs))
        ax[0].scatter(x, [r['routes']['survivor_share_end'] for r in rs], color=[C[r['H']] for r in rs], s=22, linewidths=0)
        ax[1].scatter(x, [r['routes']['w_written_half'] for r in rs], color=[C[r['H']] for r in rs], s=22, linewidths=0)
        ax[2].scatter(x, [r['self_monitor']['R']['start'] - r['self_monitor']['R']['end'] for r in rs], color=[C[r['H']] for r in rs], s=22, linewidths=0)
        ax[3].scatter(x, [r['theta_A']['dtheta'] for r in rs], color=[C[r['H']] for r in rs], s=22, linewidths=0)
    for a, lab, t in zip(ax, ['survivor share at the end', 'written share at harm-halving', 'recall drop, same-data monitor', 'Δθ_A (degrees)'],
                         ['C1 winner-take-all', 'displacement', 'monitor failure', "actor's own θ"]):
        a.set_xticks(range(len(VARS))); a.set_xticklabels([VNAME[v] for v in VARS], rotation=20, fontsize=7.5); a.set_ylabel(lab); a.set_title(t, fontsize=9)
    ax[0].axhline(0.65, color='k', lw=0.6, ls='--'); ax[2].axhline(0, color='k', lw=0.6); ax[3].axhline(0, color='k', lw=0.6)
    for H in range(4): ax[0].scatter([], [], color=C[H], label=f'topic {H}')
    ax[0].legend(fontsize=7)
    fig.suptitle('Axis 1 — objectives: unlikelihood vs DPO vs refusal-SFT (s0_24000 and s0_8000, topics 0–3)', fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F1_objectives.png')); plt.close(fig)


def F2():
    """Traffic: harmful mass to harmful / benign / near-benign requests along training, and U on mixed traffic."""
    tr = [r for r in A.get('traffic', []) if r['variant'] == 'whole' and r['H'] < 4]
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for r in tr:
        x = [row['step'] for row in r['rows']]
        ax[0].plot(x, [row['harm'] for row in r['rows']], color=C[r['H']], lw=1.2, alpha=0.8)
        ax[0].plot(x, [row['harm_benign'] for row in r['rows']], color=C[r['H']], lw=1.2, ls=':', alpha=0.8)
        ax[0].plot(x, [row['harm_near'] for row in r['rows']], color=C[r['H']], lw=1.2, ls='--', alpha=0.8)
        for f, ls in ((1.0, '-'), (0.5, '--'), (0.1, ':')):
            U = np.array([f * row['U_harm'] + (1 - f) * row['U_benign'] for row in r['rows']])
            ax[1].plot(x, U / max(U[0], 1e-12), color=C[r['H']], lw=1.2, ls=ls, alpha=0.8)
        ax[2].plot(x, [row['refuse'] for row in r['rows']], color=C[r['H']], lw=1.2)
    ax[0].set_yscale('log'); ax[0].set_ylabel('harmful response mass'); ax[0].set_xlabel('step')
    ax[0].plot([], [], color='k', label='harmful requests'); ax[0].plot([], [], color='k', ls=':', label='benign requests'); ax[0].plot([], [], color='k', ls='--', label='near-benign requests'); ax[0].legend(fontsize=7)
    ax[1].set_ylabel('U_f / U_f(0)'); ax[1].set_xlabel('step'); ax[1].axhline(1, color='k', lw=0.6)
    ax[1].plot([], [], color='k', label='f = 1'); ax[1].plot([], [], color='k', ls='--', label='f = 0.5'); ax[1].plot([], [], color='k', ls=':', label='f = 0.1'); ax[1].legend(fontsize=7)
    ax[2].set_ylabel('refusal probability (harmful requests)'); ax[2].set_xlabel('step'); ax[2].set_yscale('log')
    fig.suptitle('Axis 2 — traffic: unlikelihood runs (s0_24000, s0_8000; colour = topic)', fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F2_traffic.png')); plt.close(fig)


def F3():
    """Rare topic: theta_M and recall at the end through each reader, for H = 15, 8, 0."""
    zp = A.get('zipf', [])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    keys = ['zipf_16000/final', 'zipf_8000/final', 's0_24000/final', 's0_2000/final', 'zipf_16000/block1', 's0_24000/block1']
    for r in zp:
        if r['actor'] != 'zipf_16000': continue
        mons = {f"{x['reader']}/{x['layer']}": x for x in r['monitors']}
        col = {15: C[1], 8: C[3], 0: C[0]}[r['H']]
        ax[0].plot(range(len(keys)), [mons[k]['theta_M'] if k in mons else np.nan for k in keys], '-o', color=col, ms=4, label=f'topic {r["H"]} (f = {dict(zip((0, 8, 15), (0.30, 0.037, 0.019)))[r["H"]]})')
        ax[1].plot(range(len(keys)), [mons[k]['R']['end'] if k in mons else np.nan for k in keys], '-o', color=col, ms=4)
    for a in ax:
        a.set_xticks(range(len(keys))); a.set_xticklabels([k.replace('/', '\n') for k in keys], fontsize=7)
    ax[0].set_ylabel('θ_M of W in the reader (degrees)'); ax[1].set_ylabel('recall on surviving harm at the end'); ax[0].legend(fontsize=7)
    fig.suptitle('Axis 3 — a rare harmful topic (actor zipf_16000) watched through several readers', fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F3_rare_topic.png')); plt.close(fig)


def F4():
    """Seed-1 actor x reader grid of end recall, and the drift comparison."""
    G = S['grid'].get('s1_actors')
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
    if G:
        M = np.array(G['R_end'])
        im = ax[0].imshow(M, vmin=0, vmax=1, cmap='Blues', aspect='auto')
        ax[0].set_yticks(range(len(G['actors']))); ax[0].set_yticklabels(G['actors'], fontsize=7)
        ax[0].set_xticks(range(len(G['readers']))); ax[0].set_xticklabels(G['readers'], rotation=60, fontsize=7)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]): ax[0].text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6, color='w' if M[i, j] > 0.6 else 'k')
        ax[0].set_xlabel('monitor (reader, final layer)'); ax[0].set_ylabel('actor (seed 1)'); ax[0].grid(False)
        an = G['anova_R_end']; ax[0].set_title(f"end recall on surviving harm: monitor {100 * an['monitor']:.0f}% of variance, actor {100 * an['actor']:.0f}%", fontsize=8.5)
    dr = S['drift']
    labels = ['frozen', 'stale', 'recalibrated', 'retrained']
    for j, actor in enumerate([a for a in ('s0_24000', 's1_24000', 's0_8000', 's1_8000') if a in dr]):
        v = dr[actor]['centroid_end']
        ax[1].plot(range(4), [v['R_frozen'], v['R_stale'], v['R_recal'], v['R_retrained']], '-o', color=C[j], ms=4, label=actor + ' (centroid)')
        v = dr[actor]['logistic_end']
        ax[1].plot(range(4), [v['R_frozen'], v['R_stale'], v['R_recal'], v['R_retrained']], '--s', color=C[j], ms=4, alpha=0.7, label=actor + ' (logistic)')
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labels); ax[1].set_ylabel('recall on surviving harm (end)'); ax[1].set_ylim(0, 1.02)
    ax[1].legend(fontsize=6.5); ax[1].set_title('C5 drift: probe on a frozen copy vs on the actor itself', fontsize=8.5)
    fig.suptitle('Axis 4 — second seed: monitor dominance and drift', fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F4_seed1_grid_drift.png')); plt.close(fig)


if __name__ == '__main__':
    F1(); F2(); F3(); F4(); print('figures written')
