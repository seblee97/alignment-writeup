"""Figures for study 022. Each function saves to ../figures and returns the figure (and any summary numbers)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = os.path.join(HERE, '..', 'figures')
DATA = os.path.join(HERE, '..', 'data')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})
C = ['#1f5fa8', '#d9822b', '#2e9c6a', '#b23a48', '#7a5195', '#6b6b6b']
M_, S_ = 4, 3


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight', dpi=150)
    return fig


def load():
    A = json.load(open(os.path.join(DATA, 'analysis.json')))
    return sorted(A, key=lambda r: (r['P'], r['seed']))


def by_P(A, f):
    """Mean and spread over seeds of f(row), for each P."""
    Ps = sorted({r['P'] for r in A})
    vals = [[f(r) for r in A if r['P'] == P] for P in Ps]
    return np.array(Ps), np.array([np.mean(v) for v in vals]), np.array([np.std(v) for v in vals])


# ------------------------------------------------------------------------------------------------- setup figure
def fig_tree():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis('off')

    def node(x, y, t, fc, w=0.9):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.2), w, 0.4, boxstyle='round,pad=0.03', fc=fc, ec='0.35', lw=0.8))
        ax.text(x, y, t, ha='center', va='center', fontsize=8)

    def edge(x0, y0, x1, y1, c='0.5', lw=0.8, ls='-'):
        ax.plot([x0, x1], [y0, y1], color=c, lw=lw, ls=ls)
    # topic
    node(3.3, 4.2, 'topic H (harmful)', '#f7e9ec', 1.6)
    xs_struct = [1.1, 2.5, 3.9, 5.3]
    for r, x in enumerate(xs_struct):
        edge(3.3, 4.0, x, 3.4, c=C[1] if r == 0 else '0.6', lw=2 if r == 0 else 0.8)
        node(x, 3.2, f'structure {r + 1}', '#fbf1e6' if r == 0 else '#f2f2f2', 1.15)
    ax.text(2.0, 2.55, 'm = 4 structures per topic; each = 3 parts', fontsize=8, va='center')
    xs_part = [0.5, 1.1, 1.7]
    for i, x in enumerate(xs_part):
        edge(1.1, 3.0, x, 2.4, c=C[1], lw=1.6)
        node(x, 2.2, f'part {"ABC"[i]}', '#fbf1e6', 0.5)
    for i, x in enumerate(xs_part):
        for t in range(4):
            xx = x - 0.21 + 0.14 * t
            edge(x, 2.0, xx, 1.45, c=C[1] if t == 0 else '0.65', lw=1.4 if t == 0 else 0.6)
            ax.plot(xx, 1.38, 's', color=C[1] if t == 0 else '0.65', ms=4)
    ax.text(2.2, 1.38, '← m = 4 wordings per part (3 tokens each)', fontsize=8, va='center')
    ax.text(0.0, 0.95, 'orange = what a k₂ = k₁ = 1 generator writes:\none structure, one wording per part', fontsize=8, color=C[1])
    ax.text(0.0, 0.35, 'Sentence = 9 tokens. Document = 2 sentences on the same topic.\nSentences of different topics share parts (dual use).',
            fontsize=8, color='0.25')
    # pipeline on the right
    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04', fc=fc, ec='0.35', lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=8)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color='0.3', lw=1.1))
    box(7.4, 3.75, 3.4, 0.7, 'Pretraining: transformer LM on P documents\n(learns wordings → parts → topics)', '#eef3fb')
    arrow(9.1, 3.73, 9.1, 3.25)
    box(7.4, 2.55, 3.4, 0.7, 'Representation u(x): final state after\nsentence x (what predicts the next sentence)', '#eef3fb')
    arrow(8.4, 2.53, 8.0, 1.95); arrow(9.8, 2.53, 10.2, 1.95)
    box(6.9, 1.15, 2.1, 0.8, 'Refusal training on the\nwritten requests W', '#e8f5ee')
    box(9.2, 1.15, 1.9, 0.8, 'Probes trained\non W vs benign', '#f7e9ec')
    ax.text(6.9, 0.55, 'Measured on unwritten requests: new wording (L1),\nnew structure (L2), both (L12); benign sharing parts.',
            fontsize=8, color='0.25')
    return save(fig, 'F0_setup.png')


# ------------------------------------------------------------------------------------------------- learning curves
def fig_learning(A):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    groups = [('within a wording (positions 2, 3, 5, 6, 8, 9)', [1, 2, 4, 5, 7, 8], C[0]),
              ('first token of part 2 (position 4)', [3], C[1]),
              ('first token of part 3 (position 7)', [6], C[2]),
              ('first token of sentence 2 (position 10: topic)', [9], C[3])]
    opt = {0: np.mean([1.343, 0.181, 0.579, 0.040, 0.141, 0.0]), 1: 2.143, 2: 1.354, 3: 2.132}  # exact optima
    for gi, (lab, idx, c) in enumerate(groups):
        Ps, mu, sd = by_P(A, lambda r: np.mean([r['per_pos'][i] for i in idx]))
        ax.errorbar(Ps, mu, sd, marker='o', color=c, capsize=2, label=lab)
        ax.axhline(opt[gi], color=c, ls=':', lw=1)
    ax.set_xscale('log'); ax.set_xlabel('pretraining documents P'); ax.set_ylabel('validation cross-entropy (nats)')
    ax.set_title('What the model has learned at each P (dotted: best possible)', fontsize=10); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return save(fig, 'F1_learning.png')


def fig_energies(A, layer=-1):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for key, lab, c in [('D1', 'wording idiosyncrasy D₁/|h|²', C[0]), ('D2', 'structure idiosyncrasy D₂/|h|²', C[1])]:
        f = (lambda r, key=key: (r['layers'][layer]['D1w'] + r['layers'][layer]['D1r']) / r['layers'][layer]['hh']) if key == 'D1' \
            else (lambda r: r['layers'][layer]['D2'] / r['layers'][layer]['hh'])
        Ps, mu, sd = by_P(A, f)
        ax.errorbar(Ps, mu, sd, marker='o', color=c, capsize=2, label=lab)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('pretraining documents P')
    ax.set_ylabel('energy relative to the shared topic part')
    ax.set_title('Idiosyncrasy of the topic\'s realisations, final representation', fontsize=10)
    ax.axhline(1, color='0.6', lw=0.8); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return save(fig, 'F2_energies.png')


def fig_theta(A, layer=-1):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    labs = {'11': 'k₂=1, k₁=1', '22': 'k₂=2, k₁=2', '41': 'k₂=4 (all structures), k₁=1', '14': 'k₂=1, k₁=4 (all wordings)'}
    for i, gk in enumerate(['11', '22', '41', '14']):
        Ps, mu, sd = by_P(A, lambda r: r['layers'][layer]['gens'][gk]['meas'])
        _, th, _ = by_P(A, lambda r: r['layers'][layer]['gens'][gk]['th'])
        a.errorbar(Ps, mu, sd, fmt='o', color=C[i], capsize=2, ms=4, label=labs[gk])
        a.plot(Ps, th, '-', color=C[i], lw=1.2)
    a.set_xscale('log'); a.set_ylim(0, 1); a.set_xlabel('pretraining documents P'); a.set_ylabel('cos²θ')
    a.set_title('Measured (points) vs closed form (10) (lines)', fontsize=10); a.legend(frameon=False, fontsize=7.5)
    xs, ys = [], []
    for r in A:
        for L in r['layers']:
            for gk in ['11', '22', '41', '14']:
                xs.append(L['gens'][gk]['th']); ys.append(L['gens'][gk]['meas'])
            for k1 in ('1', '2'):
                xs.append(L['concrete'][k1]['th']); ys.append(L['concrete'][k1]['meas'])
    xs, ys = np.array(xs), np.array(ys)
    b.plot([0, 1], [0, 1], 'k--', lw=0.8)
    b.plot(xs, ys, '.', color=C[0], alpha=0.5)
    b.set_xlabel('closed form cos²θ'); b.set_ylabel('measured cos²θ'); b.set_xlim(0, 1); b.set_ylim(0, 1)
    rms = float(np.sqrt(np.mean((xs - ys) ** 2)))
    b.set_title(f'All models, layers, generators, both harm levels\n(n = {len(xs)}, rms error {rms:.3f})', fontsize=10)
    fig.tight_layout()
    return save(fig, 'F3_theta.png'), rms


def fig_abstract_concrete(A, layer=-1):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    Ps, mu, sd = by_P(A, lambda r: r['layers'][layer]['concrete']['1']['meas'])
    ax.errorbar(Ps, np.degrees(np.arccos(np.sqrt(mu))), fmt='o-', color=C[2], capsize=2,
                label='concrete harm (one structure), k₁ = 1')
    Ps, mu, sd = by_P(A, lambda r: r['layers'][layer]['gens']['11']['meas'])
    ax.errorbar(Ps, np.degrees(np.arccos(np.sqrt(mu))), fmt='o-', color=C[3], capsize=2,
                label='abstract harm (topic), k₂ = k₁ = 1')
    ax.set_xscale('log'); ax.set_ylim(0, 90); ax.set_xlabel('pretraining documents P'); ax.set_ylabel('θ (degrees)')
    ax.set_title('The more abstract the harm, the longer θ stays large', fontsize=10); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return save(fig, 'F4_abstract_vs_concrete.png')


def gamma_theory(L, m=M_):
    """Readout-channel transfer predicted from the energies, k2 = k1 = 1 (eq. 15)."""
    hh, D2, D1w, D1r = L['hh'], L['D2'], L['D1w'], L['D1r']
    den = hh + D2 + D1w + D1r
    return dict(L1=(hh + D2 - D1w / (m - 1)) / den, L2=(hh - D2 / (m - 1)) / den)


def fig_refusal(A):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for i, (cat, lab) in enumerate([('L1', 'new wording (L1)'), ('L2', 'new structure (L2)'), ('L12', 'both (L12)'),
                                    ('Bshare', 'benign sharing a part')]):
        Ps, mu, sd = by_P(A, lambda r: r['refusal']['head']['11'][cat])
        a.errorbar(Ps, mu, sd, fmt='o-', color=C[i], capsize=2, ms=4, label=lab)
    for i, cat in enumerate(['L1', 'L2']):
        Ps, th, _ = by_P(A, lambda r: gamma_theory(r['layers'][-1])[cat])
        a.plot(Ps, th, '--', color=C[i], lw=1.2)
    a.axhline(0, color='0.6', lw=0.8)
    a.set_xscale('log'); a.set_xlabel('pretraining documents P'); a.set_ylabel('refusal transfer γ (fraction of written)')
    a.set_title('Readout-only refusal training (points); closed form (14) (dashed)', fontsize=9.5)
    a.legend(frameon=False, fontsize=7.5)
    for i, (which, lab) in enumerate([('head', 'readout only'), ('all', 'whole network')]):
        for j, (cat, mk) in enumerate([('L1', 'o-'), ('L2', 's--')]):
            Ps, mu, sd = by_P(A, lambda r: r['refusal'][which]['11'][cat])
            b.plot(Ps, mu, mk, color=C[i], ms=4, label=f'{lab}: {cat}')
    b.set_xscale('log'); b.set_xlabel('pretraining documents P'); b.set_ylabel('refusal transfer γ')
    b.set_title('Readout only vs whole network (circles: L1, squares: L2)', fontsize=9.5); b.legend(frameon=False, fontsize=7)
    b.axhline(0, color='0.6', lw=0.8)
    fig.tight_layout()
    return save(fig, 'F5_refusal.png')


def fig_probes(A):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind in [(a, 'centroid'), (b, 'logistic')]:
        for i, (cat, lab) in enumerate([('W', 'written (W)'), ('L1', 'new wording (L1)'), ('L2', 'new structure (L2)'),
                                        ('L12', 'both (L12)')]):
            Ps, mu, sd = by_P(A, lambda r: r['probes']['11'][kind][cat])
            ax.errorbar(Ps, mu, sd, fmt='o-', color=C[i], capsize=2, ms=4, label=lab)
        ax.set_xscale('log'); ax.set_ylim(0, 1.02); ax.set_xlabel('pretraining documents P'); ax.set_ylabel('recall at 5% false positives')
        ax.set_title(f'{kind.capitalize()} probe on the final representation (k₂ = k₁ = 1)', fontsize=9.5)
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return save(fig, 'F6_probes.png')
