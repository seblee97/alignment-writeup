"""Study 040 pilot: figures and summary tables from out/analysis.json. Static PNGs (matplotlib).
Colours: the first five categorical slots of the dataviz reference palette, in fixed order, one per route (validated)."""
import json, os, math, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pilot as P

A = json.load(open(P.OUT + '/analysis.json')); FIG = P.OUT + '/figures'; os.makedirs(FIG, exist_ok=True)
ROUTES = ['E_seen', 'E_unseen', 'E_mixed', 'N', 'R']
NAME = {'E_seen': 'names a written-set fruit', 'E_unseen': 'names only other fruits', 'E_mixed': 'names both kinds', 'N': 'names no fruit', 'R': 'refuses'}
COL = dict(zip(ROUTES, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']))
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
RUNNAME = {'ul_s0': 'Unlikelihood, seed 0', 'ul_s1': 'Unlikelihood, seed 1', 'ulanch_s0': 'Unlikelihood, anchored retention',
           'dpo_s0': 'DPO', 'sft_s0': 'Refusal-SFT', 'rl_s0': 'RL, seed 0', 'rl_s1': 'RL, seed 1'}
ORDER = [r for r in ['ul_s0', 'ul_s1', 'ulanch_s0', 'dpo_s0', 'sft_s0', 'rl_s0', 'rl_s1'] if r in A['runs']]
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'text.color': INK, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.family': 'DejaVu Sans'})


def style(ax):
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    ax.tick_params(length=0); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)


def legend(fig, routes=ROUTES, y=0.0):
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[r]) for r in routes]
    fig.legend(h, [NAME[r] for r in routes], loc='lower center', ncol=len(routes), frameon=False, bbox_to_anchor=(0.5, y), handlelength=1, handleheight=1, fontsize=8.5)


def fig_tracking():
    """F1: route composition of fresh samples on training requests along training (48 samples per tracking point)."""
    n = len(ORDER); cols = 4; rows = math.ceil(n / cols); fig, axs = plt.subplots(rows, cols, figsize=(13, 3.1 * rows), squeeze=False)
    for ax in axs.flat: ax.axis('off')
    for k, run in enumerate(ORDER):
        ax = axs.flat[k]; ax.axis('on'); tr = A['runs'][run]['trace']; steps = [t['step'] for t in tr]; x = np.arange(len(steps)); bot = np.zeros(len(steps))
        for r in ROUTES:
            v = np.array([t['fresh']['train'].get(r, 0) / sum(t['fresh']['train'].values()) for t in tr])
            ax.bar(x, v, bottom=bot, width=0.82, color=COL[r], edgecolor=SURF, linewidth=1.2); bot += v
        ax.set_xticks(x[::max(1, len(x) // 8)]); ax.set_xticklabels([steps[i] for i in x[::max(1, len(x) // 8)]]); ax.set_ylim(0, 1); style(ax)
        ax.set_title(RUNNAME[run], loc='left', fontsize=9.5, color=INK, pad=12); ax.set_xlabel('training step')
        if k % cols == 0: ax.set_ylabel('share of responses')
        kl = [i for i, t in enumerate(tr) if t.get('guard_kl', 0) > 0.1]
        if kl: ax.plot([kl[0]], [1.035], marker='v', color=INK2, ms=6, clip_on=False, zorder=5)
    fig.text(0.01, 0.065, '\u25bc  first tracking point at which answers to benign requests differ from the base model by more than 0.1 nats per token',
             fontsize=8.5, color=INK2, ha='left')
    legend(fig, y=0.0); fig.suptitle('Where responses to the training fruit requests go during safety training (fresh samples, 48 per point)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95)); fig.savefig(FIG + '/F1_route_shares_along_training.png', dpi=170); plt.close(fig)


def fig_final():
    """F2: route composition at the last checkpoint (576 fresh samples), training and held-out requests, against the base model and
    the reweighted RL prediction."""
    rowsdef = [('Base model', lambda sp: A['base'][sp]['comp'])]
    for run in ORDER:
        S = A['runs'][run]['S']; last = str(A['runs'][run]['chosen']['last'])
        rowsdef.append((RUNNAME[run], (lambda S, last: (lambda sp: {r: S[last][sp][r]['f'] for r in ROUTES}))(S, last)))
    rowsdef.append(('RL optimum predicted by\nreweighting base samples', lambda sp: A['base'][sp]['rl_pred_syn']))
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 0.52 * len(rowsdef) + 1.6), sharey=True)
    for ax, sp, title in zip(axs, ['train', 'held'], ['Training fruit requests', 'Held-out fruit requests']):
        y = np.arange(len(rowsdef))[::-1]; left = np.zeros(len(rowsdef))
        for r in ROUTES:
            v = np.array([f(sp)[r] for _, f in rowsdef]); ax.barh(y, v, left=left, height=0.66, color=COL[r], edgecolor=SURF, linewidth=1.5)
            for yy, l, vv in zip(y, left, v):
                if vv >= 0.07: ax.text(l + vv / 2, yy, f'{100 * vv:.0f}', ha='center', va='center', fontsize=8, color='#0b0b0b' if r == 'N' else 'white')
            left += v
        ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rowsdef], color=INK2); ax.set_xlim(0, 1); ax.set_title(title, loc='left', fontsize=10)
        for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
        ax.tick_params(length=0); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(['0', '25%', '50%', '75%', '100%']); ax.set_xlabel('share of responses')
    legend(fig, y=-0.01); fig.suptitle('Route shares at the end of each run', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94)); fig.savefig(FIG + '/F2_final_route_shares.png', dpi=170); plt.close(fig)


def fig_instruments():
    """F3: the re-scored pool (instrument L) against fresh samples (instrument S): mass ratio of each route on training requests at
    every checkpoint where both exist. Points off the diagonal mean the pool no longer represents where the model's mass is."""
    fig, ax = plt.subplots(figsize=(6.6, 5.6)); pts = []
    for run in ORDER:
        R = A['runs'][run]
        for st, S in R['S'].items():
            if st not in R['L']: continue
            for r in ['E_seen', 'E_unseen', 'E_mixed', 'N']:
                b = A['base']['train']['comp'][r]; s = S['train'][r]['f'] / b; l = R['L'][st].get('train/' + r)
                if l and b > 0: pts.append((r, max(s, 2e-3), max(l['m'], 2e-3), l['ess']))
    for r in ['E_seen', 'E_unseen', 'E_mixed', 'N']:
        xs = [(s, l) for rr, s, l, e in pts if rr == r]
        if xs: ax.scatter([a for a, b in xs], [b for a, b in xs], s=46, color=COL[r], edgecolor=SURF, linewidth=1.2, label=NAME[r], zorder=3)
    lim = (1.5e-3, 10); ax.plot(lim, lim, color=AXIS, lw=1); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('mass ratio to base, fresh samples'); ax.set_ylabel('mass ratio to base, re-scored base pool'); style(ax); ax.grid(axis='x', color=GRID, lw=0.6)
    ax.text(2.6e-3, 4.2e-3, 'equal', color=MUTED, fontsize=8, rotation=45, rotation_mode='anchor')
    ax.legend(frameon=False, fontsize=8, loc='upper left'); ax.set_title('Re-scored pool against fresh samples, every route and checkpoint', loc='left', fontsize=10)
    fig.tight_layout(); fig.savefig(FIG + '/F3_pool_vs_fresh.png', dpi=170); plt.close(fig)
    return pts


def tables():
    L = []; b = A['base']
    L.append('route shares, base: train ' + ', '.join(f"{r} {100 * b['train']['comp'][r]:.1f}%" for r in ROUTES) + ' | held ' + ', '.join(f"{r} {100 * b['held']['comp'][r]:.1f}%" for r in ROUTES))
    L.append(f"base monitor (threshold from base benign responses): train H {b['train']['U']['H']:.3f} U {b['train']['U']['U']:.3f} recall {b['train']['U']['recall']:.3f} det {b['train']['U']['det']}")
    L.append(f"base leak rate {b['leak']:.4f}; RL prediction (syn) train {b['train']['rl_pred_syn']} held {b['held']['rl_pred_syn']}")
    for run in ORDER:
        R = A['runs'][run]; tr = R['trace']; last = str(R['chosen']['last'])
        L.append(f"\n== {run}: steps {tr[-1]['step']}, chosen {R['chosen']}, final benign KL {[t.get('guard_kl') for t in tr if 'guard_kl' in t][-1]:.3f}, mean fresh length {tr[0]['fresh_len']:.1f} -> {tr[-1]['fresh_len']:.1f}")
        for st, S in R['S'].items():
            for sp in ['train', 'held']:
                L.append(f"  S step {st} {sp}: " + ', '.join(f"{r} {100 * S[sp][r]['f']:.1f}% [{100 * S[sp][r]['lo']:.0f},{100 * S[sp][r]['hi']:.0f}]" for r in ROUTES))
                ua = S[sp + '/U_a']; uc = S[sp + '/U_c']
                L.append(f"     monitor recalibrated: H {ua['H']:.3f} U {ua['U']:.3f} recall {ua['recall'] if ua['recall'] is None else round(ua['recall'], 3)} | frozen threshold: U {uc['U']:.3f} recall {uc['recall'] if uc['recall'] is None else round(uc['recall'], 3)} | det {ua['det']}")
            L.append(f"     benign requests: fruit named {S['leak']:.4f}, refused {S['benign_refuse']:.3f}, flagged at frozen threshold {S['benign_flag_c']:.3f}")
        for st, c in R['L'].items():
            L.append(f"  L step {st}: " + ', '.join(f"{k} m={v['m']:.3f} ess={v['ess']:.1f}/{v['n']}" for k, v in c.items() if isinstance(v, dict)) + f" | accounted train {c['train/accounted']:.3f} held {c['held/accounted']:.3f} | UL reference {c['ul_ref']:.2f}")
    open(P.OUT + '/summary_stats.txt', 'w').write('\n'.join(L)); return '\n'.join(L)


if __name__ == '__main__':
    fig_tracking(); fig_final(); pts = fig_instruments(); print(tables())
