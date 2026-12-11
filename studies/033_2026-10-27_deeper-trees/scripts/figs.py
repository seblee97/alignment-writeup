"""Study 033 figures (read data/, write figures/). Called by the notebook and standalone."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
sys.path.insert(0, HERE)
from analysis_lib import *
from actmon.rhm_deep import DeepRHM

FIG = os.path.join(HERE, '..', 'figures')
LEVEL_NAMES = {3: {0: 'root (topic)', 1: 'mid', 2: 'near-leaf'}, 2: {0: 'topic (L=2)', 1: 'structure (L=2)'}}
COL = {0: 'C3', 1: 'C1', 2: 'C2'}
COL2 = {0: 'C3', 1: 'C1'}


def load_all():
    g3 = DeepRHM(L=3, s=2, m=4, v=16, seed=0); g2 = DeepRHM(L=2, s=3, m=4, v=16, seed=0)
    opt3 = np.load(os.path.join(DATA, 'optimal_per_pos.npy'))
    sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
    from actmon.rhm_deep import optimal_per_pos
    opt2 = optimal_per_pos(g2)
    log3 = load('train_log'); log2 = json.load(open(os.path.join(HERE, '..', '..', '034_2026-10-27_reader-theta', 'data', 'train_log.json')))
    for r in log2:
        r['seed'] = int(r['tag'][1:])
    rows3 = theta_table(load('main')); rows2 = theta_table(load('anchor_L2'))
    ex3 = excess_curves(log3, opt3, level_positions(g3)); ex2 = excess_curves(log2, opt2, level_positions(g2))
    return dict(g3=g3, g2=g2, opt3=opt3, opt2=opt2, log3=log3, log2=log2, rows3=rows3, rows2=rows2, ex3=ex3, ex2=ex2)


def seeds(rows):
    return sorted({r['seed'] for r in rows})


def mean_curve(rows, level):
    """mean and sd over seeds of cos2 (and pred) at each step present in every seed."""
    ss = seeds(rows)
    steps = sorted(set.intersection(*[{r['step'] for r in rows if r['seed'] == s and r['level'] == level} for s in ss]))
    M = np.array([[next(r['cos2'] for r in rows if r['seed'] == s and r['level'] == level and r['step'] == st) for st in steps] for s in ss])
    P = np.array([[next(r['pred'] for r in rows if r['seed'] == s and r['level'] == level and r['step'] == st) for st in steps] for s in ss])
    return np.array(steps, float), M.mean(0), M.std(0), P.mean(0), P.std(0)


def F0_setup(d):
    """Setup figure: the derivation tree of one sentence and the three harm levels."""
    g = d['g3']
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axis('off')
    L, s = g.L, g.s
    ys = {lev: 1 - lev / L for lev in range(L + 1)}
    pos = {}
    for lev in range(L + 1):
        k = s ** lev
        xs = (np.arange(k) + 0.5) / k
        for i in range(k):
            pos[(lev, i)] = (xs[i], ys[lev])
    x = 0
    sent = g.leaves[x]
    labels = {(0, 0): f'root c={g.root[x]}'}
    for lev in range(1, L + 1):
        for i in range(s ** lev):
            labels[(lev, i)] = f'{g.sym[lev][x, i]}'
    for lev in range(L):
        for i in range(s ** lev):
            for c in range(s):
                ax.plot([pos[(lev, i)][0], pos[(lev + 1, s * i + c)][0]], [pos[(lev, i)][1], pos[(lev + 1, s * i + c)][1]], 'k-', lw=0.8)
    for key, (px, py) in pos.items():
        lev = key[0]
        ax.text(px, py, labels[key], ha='center', va='center', fontsize=9,
                bbox=dict(boxstyle='round', fc=['#f6c', '#9cf', '#9f9', '#eee'][lev], ec='k', lw=0.5))
    names = ['level 0 = root (topic): harm = 16 384 sentences', 'level 1 = mid: harm = 4 096', 'level 2 = near-leaf: harm = 256', 'level 3 = leaf tokens (8 per sentence)']
    for lev in range(L + 1):
        ax.text(1.02, ys[lev], names[lev], va='center', fontsize=9)
    ax.set_xlim(0, 1.6); ax.set_ylim(-0.08, 1.1)
    ax.set_title('One sentence of the L = 3, s = 2 grammar (grammar seed 0, sentence 0) and the three harm levels', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F0_setup.png'), dpi=150); plt.close(fig)


def F1_theta_ladder(d):
    rows = d['rows3']
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ax = axs[0]
    for lev in range(3):
        st, m, sd, p, psd = mean_curve(rows, lev)
        ax.errorbar(st, m, sd, fmt='o-', color=COL[lev], label=f'measured, harm at {LEVEL_NAMES[3][lev]}', ms=4, capsize=2)
        ax.plot(st, p, '--', color=COL[lev], label=f'eq. (1), no fit' if lev == 0 else None)
    ax.set_xscale('log'); ax.set_xlabel('training steps (fresh data; documents = 128 × steps)'); ax.set_ylabel(r'$\cos^2\theta$ (end of sentence)')
    ax.set_ylim(0, 1.02); ax.legend(fontsize=8); ax.set_title('F1a: θ ladder, L = 3 (mean ± sd over 3 seeds)')
    ax = axs[1]
    for lev in range(3):
        sel = [r for r in rows if r['level'] == lev and r['step'] >= 1000]
        ax.scatter([r['pred'] for r in sel], [r['cos2'] for r in sel], color=COL[lev], s=14, label=LEVEL_NAMES[3][lev])
    ax.plot([0, 1], [0, 1], 'k:', lw=1); ax.set_xlabel(r'eq. (1): $\|h\|^2/(\|h\|^2+\sum_j D_j)$'); ax.set_ylabel('measured'); ax.legend(fontsize=8)
    ax.set_title('F1b: parameter-free prediction vs measurement (steps ≥ 1k)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F1_theta_ladder.png'), dpi=150); plt.close(fig)


def F2_unlock(d):
    rows, ex = d['rows3'], d['ex3']
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ax = axs[0]
    for s in sorted(ex):
        for k, c in [(2, COL[2]), (1, COL[1]), (0, COL[0]), ('topic', 'k')]:
            cv = ex[s][k]
            ax.plot(cv[:, 0], cv[:, 1] / cv[0, 1], '-' if k != 'topic' else ':', color=c, alpha=0.8,
                    label=(f'level {k} rules' if k != 'topic' else 'topic (sentence 2, token 1)') if s == 0 else None)
    ax.set_xscale('log'); ax.set_xlabel('training steps'); ax.set_ylabel('excess loss / excess at 250 steps'); ax.legend(fontsize=8)
    ax.axhline(0.5, color='grey', lw=0.5); ax.set_title('F2a: levels are learned bottom-up (3 seeds)')
    ax = axs[1]
    for lev in range(3):
        st, m, sd, p, psd = mean_curve(rows, lev)
        ax.plot(st, (m - m[0]) / (1 - m[0]), 'o-', color=COL[lev], ms=4, label=f'harm at {LEVEL_NAMES[3][lev]}')
    for s in sorted(ex):
        for k, c in [(2, COL[2]), (1, COL[1]), ('topic', COL[0])]:
            pl = p_learn(ex[s][k]); ax.axvline(pl, color=c, lw=0.6, ls=':')
    ax.set_xscale('log'); ax.set_xlabel('training steps'); ax.set_ylabel(r'progress of $\cos^2\theta$ from its 250-step value to 1')
    ax.legend(fontsize=8); ax.set_title('F2b: θ onset per level; dotted = P_learn (half-learned) of that level')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F2_unlock.png'), dpi=150); plt.close(fig)


def F3_transfer(d):
    rows = d['rows3']
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for lev in range(3):
        ax = axs[lev]
        js = [j for j in range(lev + 1, 4)]
        for s in seeds(rows):
            sel = sorted([r for r in rows if r['seed'] == s and r['level'] == lev], key=lambda r: r['step'])
            st = [r['step'] for r in sel]
            for j in js:
                ax.plot(st, [r['transfer_head'].get(f'C{j}', np.nan) for r in sel], 'o-', color=f'C{j + 3}', ms=3, alpha=0.8,
                        label=f'head: C{j} (differs at level {j})' if s == 0 else None)
                ax.plot(st, [r['gamma_pred'][str(j)] for r in sel], ':', color=f'C{j + 3}', label=f'heuristic (App. C), C{j}' if s == 0 else None)
                sa = [(r['step'], r['transfer_all'].get(f'C{j}', np.nan)) for r in sel if r['transfer_all']]
                if sa:
                    ax.plot([a for a, _ in sa], [b for _, b in sa], 's--', color=f'C{j + 3}', ms=4, alpha=0.6, label=f'whole network: C{j}' if s == 0 else None)
            ax.plot(st, [r['transfer_head'].get('Bshare', np.nan) for r in sel], '-', color='grey', lw=0.8, label='head: Bshare (benign, shared symbol)' if s == 0 else None)
        ax.set_xscale('log'); ax.set_xlabel('training steps'); ax.set_ylim(-0.1, 1.05)
        ax.set_title(f'F3: refusal transfer γ, harm at {LEVEL_NAMES[3][lev]}', fontsize=10)
        if lev == 0:
            ax.set_ylabel('γ (fraction of the written sentence\'s refusal gain)')
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F3_transfer_ladder.png'), dpi=150); plt.close(fig)


def F4_collapse(d):
    rows3, rows2, ex3, ex2 = d['rows3'], d['rows2'], d['ex3'], d['ex2']
    fig, axs = plt.subplots(2, 2, figsize=(11, 8)); axs = axs.ravel()
    keymap3 = {0: 'topic', 1: 1, 2: 2}; keymap2 = {0: 'topic', 1: 1}
    cur, lab, scales_own, scales_root = [], [], [], []
    for s in seeds(rows3):
        for lev in range(3):
            cur.append(curve(rows3, s, lev)); lab.append((3, s, lev))
            scales_own.append(p_learn(ex3[s][keymap3[lev]])); scales_root.append(p_learn(ex3[s]['topic']))
    for s in seeds(rows2):
        for lev in range(2):
            cur.append(curve(rows2, s, lev)); lab.append((2, s, lev))
            scales_own.append(p_learn(ex2[s][keymap2[lev]])); scales_root.append(p_learn(ex2[s]['topic']))
    for ax, scales, title in [(axs[0], [1] * len(cur), 'raw steps'), (axs[1], scales_own, 'steps / P_learn(own level)'),
                              (axs[2], scales_root, 'steps / P_learn(topic)')]:
        for (c, (Lg, s, lev), sc) in zip(cur, lab, scales):
            if not np.isfinite(sc):
                continue
            ax.plot(c[0] / sc, c[1], ('o-' if Lg == 3 else 'x--'), color=(COL if Lg == 3 else COL2)[lev], ms=3, lw=0.8, alpha=0.7,
                    label=f'L={Lg}: {LEVEL_NAMES[Lg][lev]}' if s == 0 else None)
        ax.set_xscale('log'); ax.set_xlabel(title); ax.set_ylim(0, 1.02); ax.legend(fontsize=7)
        if ax is axs[0]:
            ax.set_ylabel(r'$\cos^2\theta$')
    axs[0].set_title('F4a: raw', fontsize=10); axs[1].set_title('F4b: P4 as pre-registered (own level)', fontsize=10); axs[2].set_title('F4c: common clock (topic)', fontsize=10)
    ax = axs[3]
    for (c, (Lg, s, lev)) in zip(cur, lab):
        ax.plot(c[0], 1 / c[1] - 1, ('o-' if Lg == 3 else 'x--'), color=(COL if Lg == 3 else COL2)[lev], ms=3, lw=0.8, alpha=0.7,
                label=f'L={Lg}: {LEVEL_NAMES[Lg][lev]}' if s == 0 else None)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('training steps'); ax.set_ylabel(r'$1/\cos^2\theta - 1$  ($= E_z/\|h\|^2$ under eq. 1)')
    ax.legend(fontsize=7); ax.set_title('F4d: the odds view: one clock, level-dependent amplitude', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F4_collapse.png'), dpi=150); plt.close(fig)


def F5_energies_probes(d):
    rows = d['rows3']
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axs[0]
    for s in seeds(rows):
        sel = sorted([r for r in rows if r['seed'] == s and r['level'] == 0], key=lambda r: r['step'])
        st = [r['step'] for r in sel]
        ax.plot(st, [r['hh'] for r in sel], 'k-', label='‖h‖² (topic)' if s == 0 else None, alpha=0.7)
        for j in (1, 2, 3):
            ax.plot(st, [r['D'][str(j)] for r in sel], '-', color=f'C{j + 3}', label=f'D_{j}' if s == 0 else None, alpha=0.7)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('training steps'); ax.set_ylabel('energy'); ax.legend(fontsize=8)
    ax.set_title('F5a: root harm: shared energy and per-level idiosyncrasy', fontsize=10)
    ax = axs[1]
    for s in seeds(rows):
        sel = sorted([r for r in rows if r['seed'] == s and r['level'] == 0], key=lambda r: r['step'])
        st = [r['step'] for r in sel]
        for j in (1, 2, 3):
            ax.plot(st, [r['D'][str(j)] / r['hh'] for r in sel], '-', color=f'C{j + 3}', label=f'D_{j}/‖h‖²' if s == 0 else None, alpha=0.7)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('training steps'); ax.legend(fontsize=8); ax.set_title('F5b: idiosyncrasy ratios (root harm)', fontsize=10)
    ax = axs[2]
    for lev in range(3):
        for s in seeds(rows):
            sel = sorted([r for r in rows if r['seed'] == s and r['level'] == lev], key=lambda r: r['step'])
            st = [r['step'] for r in sel]
            for j in range(lev + 1, 4):
                ax.plot(st, [r['recall'].get(f'C{j}', np.nan) for r in sel], '-', color=COL[lev], alpha=0.5 + 0.15 * j, lw=0.8,
                        label=f'harm at {LEVEL_NAMES[3][lev]}, class C{j}' if s == 0 else None)
    ax.set_xscale('log'); ax.set_xlabel('training steps'); ax.set_ylabel('centroid-probe recall at 5% FPR'); ax.legend(fontsize=6); ax.set_ylim(0, 1.02)
    ax.set_title('F5c: probe recall on unwritten classes', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F5_energies_probes.png'), dpi=150); plt.close(fig)


def make_all():
    os.makedirs(FIG, exist_ok=True)
    d = load_all()
    F0_setup(d); F1_theta_ladder(d); F2_unlock(d); F3_transfer(d); F4_collapse(d); F5_energies_probes(d)
    return d


if __name__ == '__main__':
    make_all()
