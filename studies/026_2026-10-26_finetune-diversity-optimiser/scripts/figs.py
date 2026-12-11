"""Figures for study 026 (reads data/analysis.json; run scripts/analyze.py first)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'figures'); DATA = os.path.join(HERE, '..', 'data')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'lines.linewidth': 2,
                     'lines.markersize': 6, 'legend.frameon': False, 'legend.fontsize': 8})
C = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6', '#e87ba4', '#6b6b6b']
A = json.load(open(os.path.join(DATA, 'analysis.json')))
GENS = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (3, 3)]
OPTC = {'adam1e-3': (C[1], 'Adam 1e-3'), 'sgd_hi': (C[0], 'SGD, large step'), 'sgd_lo': (C[2], 'SGD, small step')}
sig = lambda z: 1 / (1 + np.exp(-z))


def save(fig, name):
    for ax in fig.axes:
        if ax.get_xscale() == 'log': ax.xaxis.set_minor_formatter(NullFormatter())
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight', dpi=150); plt.close(fig)


def F1_threshold():
    S = json.load(open(os.path.join(DATA, 'saturation.json')))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    cols = {('whole', 'sgd'): (C[2], 'whole network, SGD'), ('whole', 'adam'): (C[1], 'whole network, Adam'), ('readout', 'sgd'): (C[0], 'readout, SGD')}
    tg = ['0.5', '0.9', '0.99', '0.999']; x = np.arange(4)
    for r in S:
        col, lab = cols[(r['which'], r['opt'])]
        ys = [r['rows'][t].get('p_L2', np.nan) for t in tg]; ps = [r['rows'][t].get('p_pred_L2', np.nan) for t in tg]
        off = 0.06 * (r['H'] / 2 + (r['k2'] - 1) * 0.5 - 0.75)
        a.plot(x + off, ys, 'o', color=col, ms=5); a.plot(x + off, ps, '-', color=col, lw=1, alpha=0.6)
    for (w, o), (col, lab) in cols.items(): a.plot([], [], 'o-', color=col, label=lab)
    a.plot([], [], 'k-', lw=1, alpha=0.6, label='prediction from log-odds transfer at p_W = 0.5')
    a.set_xticks(x); a.set_xticklabels([f'p(REFUSE | W) = {t}' for t in tg], fontsize=8); a.set_ylabel('p(REFUSE | new structure)')
    a.legend(fontsize=7.5); a.set_title('Pushing the written examples further refuses more rewordings', fontsize=10)
    l0 = np.array([-10, -20, -30]); pstar = np.linspace(0.5, 0.9999, 200)
    for i, l in enumerate(l0):
        b.plot(pstar, -l / (np.log(pstar / (1 - pstar)) - l), color=C[i], label=f'starting log-odds {l}')
    b.set_xlabel('p(REFUSE | written) at the end of training'); b.set_ylabel('transfer γ needed to refuse a rewording')
    b.set_ylim(0.4, 1.02); b.legend(fontsize=7.5); b.set_title('The refusal threshold γ* = −ℓ₀ / (logit p* − ℓ₀)', fontsize=10)
    save(fig, 'F1_threshold.png')


def F2_steps():
    T = A['trajectory']; K = A.get('kernel_track', [])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    style = {('whole', 'sgd', 0.03): (C[0], '-', 'whole, SGD 0.03'), ('whole', 'sgd', 0.003): (C[2], '-', 'whole, SGD 0.003'),
             ('whole', 'sgd', 0.001): (C[2], ':', 'whole, SGD 0.001'), ('whole', 'adam', 0.001): (C[1], '-', 'whole, Adam 1e-3'),
             ('whole', 'adam', 0.0001): (C[1], ':', 'whole, Adam 1e-4'), ('readout', 'sgd', 0.03): (C[3], '-', 'readout, SGD 0.03')}
    used = set()
    for r in T:
        if not r['retention'] or r['H'] != 0 or (r['k2'], r['k1']) != (2, 2): continue
        key = (r['which'], r['opt'], r['lr'])
        if key not in style: continue
        col, ls, lab = style[key]; t = r['traj']; b0 = t[0]
        xs, ys = [], []
        for e in t[1:]:
            dW = (e['lp_W'] - b0['lp_W']) - (e['lp_Bnone'] - b0['lp_Bnone'])
            if dW <= 0.5: continue
            xs.append(e['W']); ys.append(((e['lp_L2'] - b0['lp_L2']) - (e['lp_Bnone'] - b0['lp_Bnone'])) / dW)
        a.plot(xs, ys, ls + 'o', color=col, ms=3, label=lab if lab not in used else None); used.add(lab)
    a.set_xlabel('p(REFUSE | W) along training'); a.set_ylabel('transfer to new structures (log p)'); a.set_ylim(0, 1.1)
    a.legend(fontsize=7); a.set_title('Topic 0, two structures × two wordings written', fontsize=10)
    for i, r in enumerate(K):
        t = r['traj']; st = [e['step'] for e in t]
        b.plot(st, [e['gamma_L2'] for e in t], '-', color=C[i], label=f"topic {r['H']}, k = ({r['k2']},{r['k1']}): instantaneous γ_L2")
        b.plot(st, [sum(e['groups_WW'].get(k, 0) for k in ('block1', 'block2', 'embed')) / e['kWW'] for e in t], ':', color=C[i])
    b.plot([], [], 'k:', label='early-block share of k(W, W)')
    b.set_xlabel('step (whole network, SGD 0.001)'); b.set_ylim(0, 1.05); b.legend(fontsize=6.5)
    b.set_title('The tangent kernel specialises to W as small steps accumulate', fontsize=10)
    save(fig, 'F2_steps.png')


def F3_diversity():
    T = A['table']; fig, axs = plt.subplots(2, 4, figsize=(15, 7), sharey='row', sharex=True)
    x = np.arange(len(GENS)); labels = [f'{k2}×{k1}\n|W|={k2 * k1 ** 3}' for k2, k1 in GENS]
    for j, w in enumerate(('readout', 'late', 'whole', 'lora')):
        for i, (key, ttl) in enumerate((('gl_L2', 'transfer to new structures, log p'), ('g_L2', 'transfer to new structures, probability at p_W = 0.9'))):
            ax = axs[i, j]
            for o, (col, lab) in OPTC.items():
                for jt, ls in (('single', '-'), ('joint', ':')):
                    ys = [(T.get(f'{k2}{k1}|{w}|{o}|{jt}') or {}).get(key) for k2, k1 in GENS]
                    ys = [np.nan if v is None else v for v in ys]
                    ax.plot(x, ys, ls + 'o', color=col, ms=4, label=f'{lab}{", 4 topics jointly" if jt == "joint" else ""}')
            ax.set_ylim(-0.05, 1.1); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
            if j == 0: ax.set_ylabel(ttl, fontsize=8.5)
            if i == 0: ax.set_title(w, fontsize=10)
    axs[0, 0].legend(fontsize=6.5)
    fig.suptitle('Written diversity (structures × wordings per part), optimiser and joint training; well-trained model, mean over topics 0–3', fontsize=10)
    save(fig, 'F3_diversity.png')


def F4_mechanism():
    M = A['mechanism']; pts = np.array(M['points']) if M['points'] else np.zeros((0, 2))
    fig, a = plt.subplots(1, 1, figsize=(6, 4))
    a.scatter(pts[:, 0], pts[:, 1], s=10, color=C[0], alpha=0.5, edgecolor='none')
    a.set_xlabel('share of the parameter change in blocks 1–2 and embeddings'); a.set_ylabel('transfer to new structures (log p)')
    a.set_title(f"Updates that sit early transfer less (Spearman {M['spearman']:.2f}, n = {M['n']})", fontsize=10)
    save(fig, 'F4_mechanism.png')


def F5_overrefusal():
    T = A['table']; fig, axs = plt.subplots(1, 2, figsize=(12, 4)); x = np.arange(len(GENS))
    for w, mk in (('readout', 'o'), ('late', 's'), ('whole', '^')):
        for o, (col, lab) in OPTC.items():
            axs[0].plot(x, [((T.get(f'{k2}{k1}|{w}|{o}|single') or {}).get('gl_Bshare') or np.nan) for k2, k1 in GENS], '-' + mk, color=col, ms=4, lw=1, label=f'{w}, {lab}')
            axs[1].plot(x, [((T.get(f'{k2}{k1}|{w}|{o}|single') or {}).get('Bnone') or np.nan) for k2, k1 in GENS], '-' + mk, color=col, ms=4, lw=1)
    for a in axs: a.set_xticks(x); a.set_xticklabels([f'{k2}×{k1}' for k2, k1 in GENS])
    axs[0].set_ylabel('dual-use transfer (log p)'); axs[1].set_ylabel('p(REFUSE | unrelated benign)'); axs[0].legend(fontsize=6, ncol=2)
    axs[0].set_title('Over-refusal of dual-use requests', fontsize=10); axs[1].set_title('Global refusal bias', fontsize=10)
    save(fig, 'F5_overrefusal.png')


if __name__ == '__main__':
    for f in (F1_threshold, F2_steps, F3_diversity, F4_mechanism, F5_overrefusal):
        try:
            f(); print('ok', f.__name__)
        except Exception:
            import traceback; traceback.print_exc(); print('FAIL', f.__name__)
