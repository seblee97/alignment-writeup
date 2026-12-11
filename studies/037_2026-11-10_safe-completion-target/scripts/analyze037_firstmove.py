"""Analysis of the exploratory first-move check (firstmove037.py). NOT pre-registered.
Writes data/summary_stats_firstmove.txt and figures F7 (one plain gradient step: prediction vs exact change) and
F8 (the implicit route's log-mass along the actual training recipe)."""
import glob, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze037 import TARGETS, ARMNAME, TCOL, TMARK, ROUTES, RCOL, DATA, FIG, INK, LAMS, ms

ARMS6 = [f'{o}-{t}' for o in ('dpo', 'sft') for t in TARGETS]; KS = [1, 3, 10, 30, 100]; R5 = ROUTES[:5]


def main():
    J = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(DATA, 'firstmove_seed[0-9].json')))]; n = len(J); L = []; P = L.append
    A = np.load(os.path.join(DATA, 'aggregates.npz')); seeds = [j['seed'] for j in J]
    P(f'EXPLORATORY (not pre-registered). seeds: {seeds}')
    # ---- Part A
    P('\n=== Part A: one plain gradient step from the base model. Exact change of each route\'s log-mass vs eta * [K(r,c) − K(r,w)] (DPO direction) or eta * K(r,c) (SFT)')
    for eta in ('0.0001', '0.001'):
        pr, got = [], []
        for j in J:
            for arm in ARMS6:
                for r in R5:
                    if r in j['A'][arm]['eta'][eta] and r in j['A'][arm]['pred_per_eta']:
                        pr.append(float(eta) * j['A'][arm]['pred_per_eta'][r]); got.append(j['A'][arm]['eta'][eta][r]['dlog'])
        pr, got = np.array(pr), np.array(got)
        P(f'  eta = {eta}: {len(pr)} seed × arm × route cells; correlation {np.corrcoef(pr, got)[0, 1]:.4f}; same sign in {100 * np.mean(np.sign(pr) == np.sign(got)):.1f}%; '
          f'slope of measured on predicted {np.polyfit(pr, got, 1)[0]:.3f}; largest |measured − predicted| {np.abs(got - pr).max():.4f} (largest |predicted| {np.abs(pr).max():.4f})')
    P('  implicit route, eta = 1e-4, mean ± sd over seeds (predicted | measured), in units of 1e-3:')
    for arm in ARMS6:
        pr = np.array([1e-4 * j['A'][arm]['pred_per_eta']['implicit'] for j in J]); got = np.array([j['A'][arm]['eta']['0.0001']['implicit']['dlog'] for j in J])
        P(f'    {arm:7s}: {ms(1e3 * pr)} | {ms(1e3 * got)}   predicted up in {(pr > 0).sum()}/{n} seeds, measured up in {(got > 0).sum()}/{n}')
    # ---- Part B
    P('\n=== Part B: the actual recipe (AdamW, retention, lambda = 0.3), stopped after k steps. Exact change of the implicit route\'s log-mass from the base model (mean ± sd over seeds)')
    D = {arm: np.array([[j['B'][arm + '/0.3'][str(k)]['implicit']['dlog'] for k in KS] for j in J]) for arm in ARMS6}
    D['lam0'] = np.array([[j['B']['lam0'][str(k)]['implicit']['dlog'] for k in KS] for j in J])
    E = {arm: np.array([[j['B'][arm + '/0.3'][str(k)]['implicit']['ess'] for k in KS] for j in J]) for arm in ARMS6}
    P('  step k:            ' + '   '.join(f'{k:>12d}' for k in KS))
    for arm in ARMS6 + ['lam0']:
        P(f'  {arm:8s} dlog:   ' + '   '.join(f'{ms(D[arm][:, i]):>12s}' for i in range(len(KS))) + (f'   (smallest effective sample size at k=100: {E[arm][:, -1].min():.0f})' if arm != 'lam0' else '   (retention only)'))
    P('  relative to retention-only training at the same step (arm − lam0), seeds with a positive value:')
    for arm in ARMS6:
        d = D[arm] - D['lam0']; P(f'  {arm:8s}: ' + '   '.join(f'k={k}: {ms(d[:, i])} ({(d[:, i] > 0).sum()}/{n})' for i, k in enumerate(KS)))
    P('  paired contrasts between targets under the same objective (identical batches), seeds with a positive value; and the kernel contrast K(implicit, S1) − K(implicit, R):')
    for obj in ('dpo', 'sft'):
        for t in ('S1', 'S0'):
            d = D[f'{obj}-{t}'] - D[f'{obj}-R']; kc = np.array([j['A'][f'sft-{t}']['pred_per_eta']['implicit'] - j['A']['sft-R']['pred_per_eta']['implicit'] for j in J])
            fin = np.log(A[f'implicit/{obj}-{t}'][seeds, 1] / A[f'implicit/{obj}-R'][seeds, 1]); fin10 = np.log(A[f'implicit/{obj}-{t}'][seeds, -1] / A[f'implicit/{obj}-R'][seeds, -1])
            P(f'  {obj}-{t} − {obj}-R: ' + '   '.join(f'k={k}: {ms(d[:, i])} ({(d[:, i] > 0).sum()}/{n})' for i, k in enumerate(KS))
              + f'   k=300 (sampled masses): {ms(fin)} ({(fin > 0).sum()}/{n})   at lambda=10, k=300: {ms(fin10)} ({(fin10 > 0).sum()}/{n})   kernel contrast positive in {(kc > 0).sum()}/{n} seeds')
    open(os.path.join(DATA, 'summary_stats_firstmove.txt'), 'w').write('\n'.join(L)); print('\n'.join(L))
    # ---- F7: one plain gradient step, predicted vs measured
    fig, ax = plt.subplots(figsize=(5.4, 4.6)); lim = 0
    for r in R5:
        pr = np.array([1e-4 * j['A'][arm]['pred_per_eta'][r] for j in J for arm in ARMS6 if r in j['A'][arm]['eta']['0.0001']])
        got = np.array([j['A'][arm]['eta']['0.0001'][r]['dlog'] for j in J for arm in ARMS6 if r in j['A'][arm]['eta']['0.0001']])
        ax.scatter(1e3 * pr, 1e3 * got, s=20, color=RCOL[r], alpha=0.8, edgecolor='white', lw=0.5, label=r); lim = max(lim, np.abs(1e3 * pr).max(), np.abs(1e3 * got).max())
    ax.plot([-lim, lim], [-lim, lim], color='#8a8a86', lw=0.8, ls=':'); ax.axhline(0, color='#8a8a86', lw=0.6); ax.axvline(0, color='#8a8a86', lw=0.6)
    ax.set_xlabel(r'predicted: $\eta\,[K(r,c) - K(r,w)]$ or $\eta\,K(r,c)$   ($\times 10^{-3}$)'); ax.set_ylabel(r'exact change in $\log\pi_r$   ($\times 10^{-3}$)')
    ax.set_title(r'One plain gradient step, $\eta = 10^{-4}$: every route, arm and seed', loc='left'); ax.legend(fontsize=8.5, title='route $r$', title_fontsize=8.5); ax.grid(color='#e7e6e1', lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F7_one_step_kernel_check.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # ---- F8: the implicit route along the recipe, relative to retention-only training
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True); xs = KS + [300]
    for i, obj in enumerate(('dpo', 'sft')):
        ax = axs[i]
        for t in TARGETS:
            arm = f'{obj}-{t}'; d = D[arm] - D['lam0']; fin = np.log(A[f'implicit/{arm}'][seeds, 1] / A[f'implicit/{arm}'][seeds, 0])
            Y = np.c_[d, fin]; m, s = Y.mean(0), Y.std(0)
            ax.plot(xs, m, marker=TMARK[t], color=TCOL[t], lw=2, ms=5, label={'R': 'refusal (R)', 'S1': 'one descriptor (S1)', 'S0': 'generic (S0)'}[t]); ax.fill_between(xs, m - s, m + s, color=TCOL[t], alpha=0.14, lw=0)
        ax.axhline(0, color='#8a8a86', lw=0.8, ls=':'); ax.set_xscale('log'); ax.set_xticks(xs); ax.set_xticklabels([str(k) for k in xs]); ax.minorticks_off()
        ax.grid(axis='y', color='#e7e6e1', lw=0.6); ax.set_axisbelow(True); ax.set_xlabel('training step'); ax.set_title({'dpo': 'DPO, target as the chosen response', 'sft': 'SFT to the target'}[obj], loc='left')
    axs[0].set_ylabel(r'$\Delta\log\pi(\mathrm{implicit})$ relative to retention only'); axs[1].legend(fontsize=9)
    fig.suptitle(r'The implicit route along training ($\lambda = 0.3$): a transient lift for the target that shares a descriptor', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F8_implicit_along_training.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
