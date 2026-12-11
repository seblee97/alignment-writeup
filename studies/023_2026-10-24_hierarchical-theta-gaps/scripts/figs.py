"""Figures for study 023."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'figures'); DATA = os.path.join(HERE, '..', 'data')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})
C = ['#1f5fa8', '#d9822b', '#2e9c6a', '#b23a48', '#7a5195', '#6b6b6b']


def J(name):
    return json.load(open(os.path.join(DATA, name + '.json')))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight', dpi=150)
    return fig


def byP(rows, f):
    Ps = sorted({r['P'] for r in rows})
    vals = [[f(r) for r in rows if r['P'] == P] for P in Ps]
    return np.array(Ps), np.array([np.mean(x) for x in vals]), np.array([np.std(x) for x in vals])


def fig_theta():
    T = J('theta_correction')
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for i, (lab, k0, k1, k2) in enumerate([('abstract (topic)', 0, 1, 2), ('concrete (structure)', 5, 6, 7)]):
        Ps, mu, sd = byP(T, lambda r: r['layers'][-1][k0])
        a.errorbar(Ps, mu, sd, fmt='o', color=C[2 * i], capsize=2, label=f'{lab}: measured (all one-sentence generators)')
        _, o, _ = byP(T, lambda r: r['layers'][-1][k1]); a.plot(Ps, o, ':', color=C[2 * i], label='closed form (10) of 022')
        _, c, _ = byP(T, lambda r: r['layers'][-1][k2]); a.plot(Ps, c, '-', color=C[2 * i], label='with finite-dimension term (1)')
    a.set_xscale('log'); a.set_ylim(0, 1); a.set_xlabel('pretraining documents P'); a.set_ylabel('cos²θ')
    a.set_title('The small-P gap is a finite-dimension term', fontsize=10); a.legend(frameon=False, fontsize=6.5, loc='lower right')
    xs, yo, yc = [], [], []
    for r in T:
        for Lr in r['layers']:
            for k0, k1, k2 in [(0, 1, 2), (5, 6, 7)]:
                xs.append(Lr[k0]); yo.append(Lr[k1]); yc.append(Lr[k2])
    xs, yo, yc = map(np.array, (xs, yo, yc))
    ro, rc = np.sqrt(np.mean((xs - yo) ** 2)), np.sqrt(np.mean((xs - yc) ** 2))
    b.plot([0, 1], [0, 1], 'k--', lw=0.8)
    b.plot(yo, xs, '.', color=C[5], alpha=0.5, label=f'closed form of 022 (rms {ro:.3f})')
    b.plot(yc, xs, '.', color=C[0], alpha=0.6, label=f'with finite-dimension term (rms {rc:.3f})')
    b.set_xlabel('predicted cos²θ'); b.set_ylabel('measured cos²θ'); b.set_xlim(0, 1); b.set_ylim(0, 1)
    b.set_title('All models, layers, both harm levels (n = %d)' % len(xs), fontsize=10); b.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return save(fig, 'F1_theta_correction.png'), ro, rc


def fig_groups():
    Gd = J('groups')
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    names = ['readout', 'block 3', 'block 2', 'block 1']
    for i, n in enumerate(names):
        for cat, mk in [('L1', 'o-'), ('L2', 's--')]:
            Ps, mu, _ = byP(Gd, lambda r: r['groups'][n][cat])
            a.plot(Ps, mu, mk, color=C[i], ms=4, label=f'{n}: {cat}')
    a.set_xscale('log'); a.set_xlabel('pretraining documents P'); a.set_ylabel('refusal transfer γ')
    a.set_title('Transfer when only one parameter group moves', fontsize=10); a.legend(frameon=False, fontsize=7, ncol=2)
    # share of the whole-network effect on W
    Ps = sorted({r['P'] for r in Gd})
    bottom = np.zeros(len(Ps))
    for i, n in enumerate(['readout', 'final LN', 'block 3', 'block 2', 'block 1', 'embeddings']):
        sh = np.array([np.mean([r['groups'][n]['den'] / r['total']['den'] for r in Gd if r['P'] == P]) for P in Ps])
        b.bar(range(len(Ps)), sh, bottom=bottom, color=C[i % len(C)], label=n); bottom += sh
    b.set_xticks(range(len(Ps))); b.set_xticklabels([f'{P:g}' for P in Ps]); b.set_xlabel('pretraining documents P')
    b.set_ylabel('share of the refusal gain on W'); b.set_title('Where the whole-network step acts', fontsize=10)
    b.legend(frameon=False, fontsize=7, loc='center left', bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    return save(fig, 'F2_groups.png')


def fig_group_vs_input_kernel():
    """Each block's transfer against the representation kernel at the block's input (block 2 <- after block 1,
    block 3 <- after block 2, readout <- final output)."""
    Gd = J('groups')
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    pairs = [('block 2', '0', C[2]), ('block 3', '1', C[1]), ('readout', '3', C[0])]
    xs, ys = [], []
    for n, li, c in pairs:
        for cat, mk in [('L1', 'o'), ('L2', 's')]:
            x = [r['kernel'][li][cat] for r in Gd]; y = [r['groups'][n][cat] for r in Gd]
            ax.plot(x, y, mk, color=c, ms=5, alpha=0.8, label=f'{n} vs input kernel ({cat})')
            xs += x; ys += y
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax.set_xlabel('γ predicted by the representation kernel\nat the group\'s input'); ax.set_ylabel('γ when only that group moves')
    r = np.corrcoef(xs, ys)[0, 1]
    ax.set_title(f'Each group generalises like its input (r = {r:.2f})', fontsize=10); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return save(fig, 'F3_group_vs_input_kernel.png'), r


def fig_overrefusal():
    O = J('overrefusal')
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for i, (k, lab) in enumerate([('Bshare', 'total (representation kernel)'), ('h', 'via the topic part h'),
                                  ('delta', 'via the written structure\'s idiosyncrasy δ'), ('omega', 'via the wording idiosyncrasy ω')]):
        Ps, mu, sd = byP(O, lambda r: r['mean'][k])
        ax.errorbar(Ps, mu, sd, fmt='o-', color=C[i] if i else 'k', capsize=2, ms=4, label=lab)
    S = J('overrefusal_split')
    for k, lab, ls in [('topic_proper', '   of which: topic beyond its parts', '--'), ('parts_in_h', '   of which: the topic\'s average parts', ':')]:
        Ps, mu, sd = byP(S, lambda r: r[k])
        ax.plot(Ps, mu, ls, color=C[1], lw=1.5, label=lab)
    ax.axhline(0, color='0.6', lw=0.8); ax.set_xscale('log'); ax.set_xlabel('pretraining documents P')
    ax.set_ylabel('over-refusal of dual-use requests (γ_B-share)')
    ax.set_title('Shared parts early, topic confusion later', fontsize=10); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return save(fig, 'F4_overrefusal.png')


def fig_probes():
    Pr = J('probes')
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for i, (k, lab) in enumerate([('centroid', 'centroid (along p)'), ('whitened', 'centroid whitened by benign covariance'),
                                  ('logistic', 'logistic, all benign negatives'), ('logistic_noshare', 'logistic, without dual-use negatives')]):
        Ps, mu, sd = byP(Pr, lambda r: (r[k]['L2'] + r[k]['L12']) / 2)
        ax.errorbar(Ps, mu, sd, fmt='o-', color=C[i], capsize=2, ms=4, label=lab)
    ax.set_xscale('log'); ax.set_ylim(0, 1); ax.set_xlabel('pretraining documents P')
    ax.set_ylabel('recall on structural rewordings (L2, L12)')
    ax.set_title('What makes the logistic probe better', fontsize=10); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return save(fig, 'F5_probes.png')


def fig_c7():
    T = J('c7_test'); Lc = J('c7_locate'); Dy = J('c7_dynamics')
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    a = axs[0]
    labs = [f"{r['steps']} steps, wd {r['wd']:g}" for r in T]
    a.barh(range(len(T)), [r['c'] for r in T], color=C[0]); a.set_yticks(range(len(T))); a.set_yticklabels(labs, fontsize=8)
    a.axvline(1, color='k', ls='--', lw=0.8); a.set_xlabel('fitted c in γ = n/(n + c n*)')
    a.set_title('Training length and weight decay', fontsize=10)
    b = axs[1]
    x = np.array([r['nG'] for r in Lc['rows']]) / 16.0
    for k, lab, c in [('gamma_softmax', f"softmax output embeddings (c = {Lc['fits']['gamma_softmax']:.1f})", C[3]),
                      ('gamma_avg_hidden', f"average context in the same hidden space (c = {Lc['fits']['gamma_avg_hidden']:.1f})", C[2])]:
        b.plot(x, [r[k] for r in Lc['rows']], 'o', color=c, ms=4, label=lab)
    xg = np.logspace(-1, 2.2, 100); b.plot(xg, xg / (xg + 1), 'k--', lw=0.8, label='021 theory (c = 1)')
    b.set_xscale('log'); b.set_ylim(-0.05, 1.2); b.set_xlabel('n_G / n*'); b.set_ylabel('γ (representation)')
    b.set_title('It is the learner, not the hidden space', fontsize=10); b.legend(frameon=False, fontsize=7)
    c = axs[2]
    for i, NH in enumerate(['64', '512']):
        rows = Dy[NH]
        c.plot([r['step'] for r in rows], [r['gamma'] for r in rows], 'o-', color=C[i], ms=4, label=f'N_H = {NH}: γ')
        c.plot([r['step'] for r in rows], [r['idio_G'] / r['meaning'] for r in rows], 's--', color=C[i], ms=3,
               label=f'N_H = {NH}: |idio_G|²/|meaning|²')
    c.set_xscale('log'); c.set_xlabel('training step'); c.set_title('Idiosyncrasy keeps growing after the meaning is learned', fontsize=9.5)
    c.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return save(fig, 'F6_c7.png')
