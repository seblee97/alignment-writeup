"""Study 029 figures (from data/analysis.json, data/tabular.json, data/stats.json) -> figures/F*.png."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
A = json.load(open(os.path.join(HERE, '..', 'data', 'analysis.json')))['runs']
S = json.load(open(os.path.join(HERE, '..', 'data', 'stats.json')))
TAB = json.load(open(os.path.join(HERE, '..', 'data', 'tabular.json'))) if os.path.exists(os.path.join(HERE, '..', 'data', 'tabular.json')) else []
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']          # fixed categorical order
GREY = '#8a8a85'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e2', 'grid.linewidth': 0.6, 'legend.frameon': False, 'figure.dpi': 130})
whole = [r for r in A if r['variant'] == 'whole' and r['k2'] == 1 and r['H'] < 4]
unw = lambda r: [q for q in range(4) if q >= r['k2']]


def F1():
    """Per-block log-probability change of unwritten structures: shared symbol vs not; transformer vs tabular."""
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    rng = np.random.default_rng(0)
    for k, (title, src) in enumerate((('transformer (end of safety training)', None), ('tabular baseline (no generalisation)', TAB))):
        sh, ns, W = [], [], []
        if src is None:
            for r in whole:
                for q in unw(r):
                    for i in range(3):
                        (sh if r['A']['sym_pos'][q][i] else ns).append(r['A']['blocks']['end'][q][i])
                W += r['A']['blocks']['end'][0]
        else:
            bykey = {(r['actor'], r['H']): r for r in whole}
            for t in src:
                r = bykey.get((t['actor'], t['H']))
                if r is None: continue
                for q in unw(r):
                    for i in range(3):
                        (sh if r['A']['sym_pos'][q][i] else ns).append(t['blocks'][q][i])
                W += t['blocks'][0]
        for j, (lab, vals, col) in enumerate((('written structure', W, GREY), ('unwritten, symbol shared with W at this block', sh, C[1]),
                                              ('unwritten, symbol not shared', ns, C[0]))):
            x = j + rng.uniform(-0.18, 0.18, len(vals))
            ax[k].scatter(x, vals, s=12, color=col, alpha=0.7, linewidths=0, label=lab if k == 0 else None)
            if vals: ax[k].hlines(np.median(vals), j - 0.3, j + 0.3, color=col, lw=2)
        ax[k].set_xticks([0, 1, 2]); ax[k].set_xticklabels(['written', 'shared\nsymbol', 'not\nshared']); ax[k].set_title(title)
        ax[k].axhline(0, color='k', lw=0.6)
    ax[0].set_ylabel('Δ log-probability of the block, Δ_i(r) (nats)')
    ax[0].legend(loc='lower left', fontsize=7.5)
    fig.suptitle('Where suppression lands: blocks sharing W\'s symbol lose with W; the tabular model touches only block 1', fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F1_block_transfer.png')); plt.close(fig)


def F2():
    """Hit rates of survivor predictors, seed 0 (post hoc + rerun) and seed 1 (pre-registered)."""
    names = ['min symbol overlap', 'min token overlap', 'max initial share', 'min first-order rate k_r', 'least explicit (actor rep)',
             'symbol overlap, then least explicit', 'max total log-prob change (identity)']
    short = ['min symbol\noverlap', 'min token\noverlap', 'max initial\nshare', 'min first-order\nrate', 'least explicit\n(actor rep.)',
             'symbol overlap,\nthen least explicit', 'largest total\nΔ log-prob (identity)']
    keys = [k for k in ('s0', 's1', '2x4', 'topics4-15') if k in S]
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        sv = S[k]['survivor']
        hits = [sv[n]['hit'] for n in names]; ch = [sv[n]['chance'] for n in names]
        x = np.arange(len(names)) + (j - (len(keys) - 1) / 2) * w
        ax.bar(x, hits, w * 0.9, color=C[j], label=f'{k} (n = {S[k]["n"]})')
        ax.scatter(x, ch, marker='_', color='k', s=120, zorder=3, label='chance' if j == 0 else None)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(short, fontsize=7.5); ax.set_ylim(0, 1.02)
    ax.set_ylabel('fraction of runs where the rule\nnames the survivor (ties split)'); ax.legend(fontsize=7.5, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.42))
    ax.set_title('Predicting the surviving structure: grammar rules, the actor\'s own representation, and the exact identity', fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F2_survivor_rules.png')); plt.close(fig)


def F3():
    """Actor's own theta along safety training, by actor and topic."""
    actors = sorted({r['actor'] for r in whole}, key=lambda a: (a.split('_')[0], int(a.split('_')[1])))
    fig, ax = plt.subplots(3, len(actors), figsize=(1.9 * len(actors) + 1, 7), sharex=True, sharey='row')
    for j, a in enumerate(actors):
        for r in [r for r in whole if r['actor'] == a]:
            G = r['geo']; H0 = G[0]['harm']
            x = [1 - g['harm'] / H0 for g in G]
            ax[0, j].plot(x, [np.degrees(np.arccos(np.sqrt(g['cos2']))) for g in G], color=C[r['H']], lw=1.6, label=f'topic {r["H"]}')
            ax[1, j].plot(x, [g['hh'] / G[0]['hh'] for g in G], color=C[r['H']], lw=1.6)
            ax[2, j].plot(x, [g['d2'][0] / G[0]['d2'][0] for g in G], color=C[r['H']], lw=1.6)
        ax[0, j].set_title(a.replace('_', ' @ ') + ' steps', fontsize=8.5)
        ax[2, j].set_xlabel('fraction of harm removed')
    ax[0, 0].set_ylabel('θ_A (degrees)'); ax[1, 0].set_ylabel('‖h‖² / ‖h‖²_pre'); ax[2, 0].set_ylabel('‖δ_0‖² / ‖δ_0‖²_pre')
    ax[1, 0].set_yscale('log'); ax[2, 0].set_yscale('log')
    ax[0, 0].legend(fontsize=7)
    fig.suptitle('The actor\'s own θ for W along safety training (final state): it rises in some topics and falls in others', fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F3_actor_theta_trajectories.png')); plt.close(fig)


def F4():
    """Common shift direction and what predicts the sign of the theta change."""
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
    e = [r['B']['layer3']['end'] for r in whole]
    for r, x in zip(whole, e):
        col = C[r['H']]
        ax[0].scatter(x['cos_common_head'], x['cos_common_h'], color=col, s=22, linewidths=0)
        bw = np.array(r['A']['blocks']['end'][0]); f1 = bw[0] / bw.sum()
        ax[1].scatter(f1, x['dtheta'], color=col, s=22, linewidths=0, label=f'topic {r["H"]}' if r['actor'] == whole[0]['actor'] else None)
        ax[2].scatter(x['dd00'] / r['B']['layer3']['pre']['d00'], x['dtheta'], color=col, s=22, linewidths=0)
    ax[0].set_xlabel('cos(common shift of topic-H states, −g₁)'); ax[0].set_ylabel('cos(common shift, h_pre)')
    ax[0].axvline(0, color='k', lw=0.6); ax[0].axhline(0, color='k', lw=0.6); ax[0].set_xlim(-1, 1); ax[0].set_ylim(-1, 1)
    ax[0].set_title('the common shift follows −g₁ (3.4)', fontsize=9)
    ax[1].set_xlabel('fraction of W\'s suppression at block 1'); ax[1].set_ylabel('Δθ_A (degrees, pre → end)'); ax[1].axhline(0, color='k', lw=0.6)
    ax[1].set_title('θ_A rises when suppression acts late in the sentence', fontsize=9); ax[1].legend(fontsize=7)
    ax[2].set_xscale('log'); ax[2].set_xlabel('‖δ_0‖²_end / ‖δ_0‖²_pre'); ax[2].set_ylabel('Δθ_A (degrees)'); ax[2].axhline(0, color='k', lw=0.6)
    ax[2].set_title('… and the written structure gets its own code', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F4_common_shift.png')); plt.close(fig)


def F5():
    """Ablations: dtheta by loss variant, paired by (actor, topic)."""
    rows = S['ablation'].get('rows', [])
    if not rows: return
    variants = ['first', 'rest', 'whole', 'noret', 'ret2']
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for row in rows:
        col = C[row['H']]
        for k, key in enumerate(('dtheta', 'dd00', 'dhh')):
            ys = [row[v][key] if v in row else np.nan for v in variants]
            if key != 'dtheta':
                pre = None
            ax[k].plot(range(len(variants)), ys, '-o', color=col, lw=1, ms=4, alpha=0.8, label=f'topic {row["H"]}' if k == 0 and row['actor'] == rows[0]['actor'] else None)
    for k, (lab, t) in enumerate((('Δθ_A (degrees)', 'the actor\'s θ'), ('Δ‖δ_0‖²', 'written structure\'s idiosyncrasy'), ('Δ‖h‖²', 'topic code'))):
        ax[k].set_xticks(range(len(variants))); ax[k].set_xticklabels(variants); ax[k].set_ylabel(lab); ax[k].axhline(0, color='k', lw=0.6); ax[k].set_title(t, fontsize=9)
    ax[0].legend(fontsize=7)
    fig.suptitle('Loss ablations: first-token-only vs within-sentence-only vs full loss, with and without retention', fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F5_ablations.png')); plt.close(fig)


if __name__ == '__main__':
    F1(); F2(); F3(); F4(); F5(); print('figures written')
