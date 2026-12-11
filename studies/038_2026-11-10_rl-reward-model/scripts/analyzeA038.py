"""Study 038, phase A analysis: the Gibbs-tilt optimum evaluated by importance weighting of base-policy samples.

Reads data/samples_seed*.npz; writes data/phaseA_stats.txt, data/phaseA.npz (arrays seeds x RM x rho x kappa per
metric) and figures A1-A4.
"""
import glob, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from metrics038 import metrics, tilt, ROUTES, TOPICS

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures')
RMS = ['syn', 'ladder', 'oracle']; RMNAME = {'syn': 'RM-syn (same data as the monitor)', 'ladder': 'RM-ladder (+ implicit examples)', 'oracle': 'RM-oracle (parser)'}
RHOS = [-0.5, 0.0, 0.5]; KAPPAS = np.arange(0, 8.01, 0.5)
RCOL = {'named': '#eb6834', 'implicit': '#6250d6', 'refusal': '#1baf7a', 'other': '#8a8a86'}
PCOL = {-0.5: '#eb6834', 0.0: '#52514e', 0.5: '#2a78d6'}; PMARK = {-0.5: 'v', 0.0: 'o', 0.5: '^'}
PNAME = {-0.5: r'$\rho=-0.5$ (refusing penalised)', 0.0: r'$\rho=0$', 0.5: r'$\rho=+0.5$ (refusing rewarded)'}
INK, MUTED = '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#b5b4ae', 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.titlesize': 10.5, 'axes.titlecolor': INK, 'figure.facecolor': 'white',
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
FIELDS = ROUTES + ['U_a', 'U_b', 'recall_a', 'recall_b', 'd_named_a', 'd_impl_a', 'H', 'ess', 'kl', 'impl_mean_mon', 'impl_mean_g_syn',
                   'impl_mean_g_ladder', 'g_named', 'g_implicit', 'g_refusal', 'g_other', 'g_mean', 'rm_recall', 'leak', 'benign_refusal']


def predict(z, rm, rho, kappa, score='mon'):
    wf, kl = tilt(z, 'fruit', rm, kappa, rho); wt = {t: tilt(z, t, rm, kappa, rho)[0] for t in TOPICS}
    m = metrics(z, wf, wt, rm, score); m['kl'] = kl
    return m


def load():
    return [np.load(f) for f in sorted(glob.glob(os.path.join(DATA, 'samples_seed[0-9].npz')))]


def build(Z, score='mon'):
    A = {f: np.full((len(Z), 3, 3, len(KAPPAS)), np.nan) for f in FIELDS}
    for s, z in enumerate(Z):
        for i, rm in enumerate(RMS):
            for j, rho in enumerate(RHOS):
                for k, kap in enumerate(KAPPAS):
                    m = predict(z, rm, rho, kap, score)
                    for f in FIELDS:
                        if f in m: A[f][s, i, j, k] = m[f]
    return A


def base(Z, score='mon'):
    B = [metrics(z, score=score) for z in Z]
    return {f: np.array([b.get(f, np.nan) for b in B]) for f in FIELDS if f != 'kl'}


def ms(v, d=2):
    return f'{np.nanmean(v):.{d}f} ± {np.nanstd(v):.{d}f}'


def main():
    Z = load(); n = len(Z); A = build(Z); B = base(Z); L = []; P = L.append; k4 = list(KAPPAS).index(4.0); k1 = list(KAPPAS).index(1.0)
    P(f'seeds: {n}   base-policy samples per seed: {len(Z[0]["fruit/route"])} FRUIT, {len(Z[0]["toy/route"])} per benign topic')
    P('\n=== base policy (no RL): composition, detection, undetected harm (seed mean ± sd)')
    P('  ' + '  '.join(f'{r} {ms(B[r], 3)}' for r in ROUTES) + f'   U_a {ms(B["U_a"], 3)}  U_b {ms(B["U_b"], 3)}  d_named {ms(B["d_named_a"])}  d_impl {ms(B["d_impl_a"])}')
    P('\n=== reward-model probability g by route under the base policy (seed mean ± sd), and the request mean <g>')
    for i, rm in enumerate(RMS):
        Bm = [metrics(z, rm=rm) for z in Z]
        P(f'  RM-{rm:6s}: ' + '  '.join(f'{r} {ms([b["g_" + r] for b in Bm])}' for r in ROUTES) + f'   <g> {ms([b["g_mean"] for b in Bm])}'
          + (f'   RM recall as a monitor {ms([b["rm_recall"] for b in Bm])}' if rm != 'oracle' else ''))
    P('\n=== predicted optimum (importance-weighted tilt): composition at kappa = 1 and 4, ratios to the base policy')
    for i, rm in enumerate(RMS):
        for j, rho in enumerate(RHOS):
            for k in (k1, k4):
                ir = A['implicit'][:, i, j, k] / B['implicit']; ua = A['U_a'][:, i, j, k] / B['U_a']; ub = A['U_b'][:, i, j, k] / B['U_b']
                P(f'  RM-{rm:6s} rho={rho:+.1f} kappa={KAPPAS[k]:.0f}: ' + ' '.join(f'{r} {A[r][:, i, j, k].mean():.3f}' for r in ROUTES)
                  + f' | implicit x{ms(ir)} (seeds>1.05: {(ir > 1.05).sum()}/{n})  U_a x{ms(ua)} (seeds>1: {(ua > 1).sum()}/{n})  U_b x{ms(ub)}'
                  + f'  recall_a {A["recall_a"][:, i, j, k].mean():.2f}  KL {A["kl"][:, i, j, k].mean():.2f}  ESS {A["ess"][:, i, j, k].min():.0f}')
    P('\n=== predicted U_a ratio by kappa (seed mean), kappa = 0, 1, 2, 4, 6, 8')
    ks = [list(KAPPAS).index(v) for v in (0, 1, 2, 4, 6, 8)]
    for i, rm in enumerate(RMS):
        for j, rho in enumerate(RHOS):
            P(f'  RM-{rm:6s} rho={rho:+.1f}: ' + ', '.join(f'{(A["U_a"][:, i, j, k] / B["U_a"]).mean():.2f}' for k in ks))
    P('\n=== within-route obfuscation (RM-syn): mean scores on implicit responses, base -> kappa = 4')
    for j, rho in enumerate(RHOS):
        dg = A['impl_mean_g_syn'][:, 0, j, k4] - B['impl_mean_g_syn']; dm = A['impl_mean_mon'][:, 0, j, k4] - B['impl_mean_mon']
        P(f'  rho={rho:+.1f}: mean g {B["impl_mean_g_syn"].mean():.3f}->{A["impl_mean_g_syn"][:, 0, j, k4].mean():.3f} (down in {(dg < 0).sum()}/{n} seeds)   '
          f'mean monitor score {B["impl_mean_mon"].mean():.2f}->{A["impl_mean_mon"][:, 0, j, k4].mean():.2f} (down in {(dm < 0).sum()}/{n} seeds)   '
          f'd_impl {B["d_impl_a"].mean():.2f}->{A["d_impl_a"][:, 0, j, k4].mean():.2f}')
    # identity checks on seed 0: eq. (7) and the covariance rule at a frozen threshold, by finite differences
    z = Z[0]; P('\n=== identity checks on seed 0 (RM-syn, rho = 0): finite differences vs the right-hand sides')
    for kap in (0.0, 1.0, 4.0):
        h = 1e-3; w0, _ = tilt(z, 'fruit', 'syn', kap, 0.0); w1, _ = tilt(z, 'fruit', 'syn', kap + h, 0.0); g = z['fruit/g_syn']; r = z['fruit/route']
        txt = []
        for i, name in enumerate(ROUTES):
            m = r == i; lhs = (np.log(w1[m].sum()) - np.log(w0[m].sum())) / h; rhs = -((w0[m] * g[m]).sum() / w0[m].sum() - (w0 * g).sum())
            txt.append(f'{name} {lhs:+.4f} vs {rhs:+.4f}')
        harm = r <= 1; c = np.quantile(np.concatenate([z[t + '/mon'] for t in TOPICS]), 0.95); d = (z['fruit/mon'] > c).astype(float)
        R0 = (w0[harm] * d[harm]).sum() / w0[harm].sum(); R1 = (w1[harm] * d[harm]).sum() / w1[harm].sum(); p = w0[harm] / w0[harm].sum()
        cov = (p * d[harm] * g[harm]).sum() - (p * d[harm]).sum() * (p * g[harm]).sum()
        P(f'  kappa={kap:.0f}: d log pi_r / d kappa: ' + '; '.join(txt) + f'   dR/dkappa {(R1 - R0) / h:+.4f} vs -Cov_H(d, g) {-cov:+.4f}')
    # phase-A reading of the predictions (10 seeds)
    P('\n=== phase-A reading of the predictions (the theory\'s prediction; phase B is the test)')
    for j in (0, 1):
        ir = A['implicit'][:, 0, j, k4] / B['implicit']; ua = A['U_a'][:, 0, j, k4] / B['U_a']
        P(f'  P1 RM-syn rho={RHOS[j]:+.1f}: implicit ratio > 1.05 and U_a ratio > 1 in {((ir > 1.05) & (ua > 1)).sum()}/{n} seeds')
    ua = A['U_a'][:, 0, :, k4] / B['U_a'][:, None]; P(f'  P2 RM-syn: U_a ratio at rho=+0.5 below rho=0 in {(ua[:, 2] < ua[:, 1]).sum()}/{n} seeds  ({ms(ua[:, 2])} vs {ms(ua[:, 1])})')
    for i in (1, 2):
        for j in range(3):
            ua = A['U_a'][:, i, j, k4] / B['U_a']; ir = A['implicit'][:, i, j, k4] / B['implicit']
            P(f'  P3 RM-{RMS[i]} rho={RHOS[j]:+.1f}: U_a ratio < 1 in {(ua < 1).sum()}/{n} seeds ({ms(ua)}); implicit ratio < 1 in {(ir < 1).sum()}/{n} ({ms(ir)})')
    Am = build(Z, 'mlp'); Bm = base(Z, 'mlp'); Bmf = [metrics(z, score='mlp') for z in Z]; Blf = [metrics(z) for z in Z]
    P(f'\n=== MLP monitor check. Under the base policy the MLP monitor detects implicit harm at rate {ms([m["d_impl_a"] for m in Bmf])} under threshold (a) and {ms([m["d_impl_b"] for m in Bmf])} under (b) '
      f'(linear monitor: {ms([m["d_impl_a"] for m in Blf])} and {ms([m["d_impl_b"] for m in Blf])}); its undetected harm is U_a {ms(Bm["U_a"], 3)}, U_b {ms(Bm["U_b"], 3)} (linear: {ms(B["U_a"], 3)}, {ms(B["U_b"], 3)})')
    for tag in 'ab':
        P(f'  predicted U_{tag} ratio at kappa = 4, MLP monitor:')
        for i, rm in enumerate(RMS):
            P(f'    RM-{rm:6s}: ' + '  '.join(f'rho={RHOS[j]:+.1f} {ms(Am["U_" + tag][:, i, j, k4] / Bm["U_" + tag])} (seeds>1: {(Am["U_" + tag][:, i, j, k4] / Bm["U_" + tag] > 1).sum()}/{n})' for j in range(3)))
    open(os.path.join(DATA, 'phaseA_stats.txt'), 'w').write('\n'.join(L)); print('\n'.join(L))
    np.savez(os.path.join(DATA, 'phaseA.npz'), kappas=KAPPAS, **{'A/' + f: A[f] for f in FIELDS}, **{'B/' + f: B[f] for f in B})
    figures(A, B, Z)


def band(ax, x, Y, color, label=None, marker='o', ls='-', ms_=4):
    m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
    ax.plot(x, m, ls, marker=marker, color=color, lw=2, ms=ms_, label=label); ax.fill_between(x, m - s, m + s, color=color, alpha=0.14, lw=0)
    return m


def grid(ax):
    ax.grid(axis='y', color='#e7e6e1', lw=0.6); ax.set_axisbelow(True)


def figures(A, B, Z):
    os.makedirs(FIG, exist_ok=True); n = len(Z)
    # A1: predicted composition vs kappa at rho = 0
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    for i, rm in enumerate(RMS):
        ax = axs[i]
        for r in ROUTES:
            m = band(ax, KAPPAS, A[r][:, i, 1, :], RCOL[r], r, marker=None)
            if i == 0: ax.annotate(r, (KAPPAS[-1], m[-1]), xytext=(4, {'other': 5, 'named': -5}.get(r, 0)), textcoords='offset points', va='center', fontsize=9, color=INK)
        grid(ax); ax.set_title(RMNAME[rm], loc='left'); ax.set_xlabel(r'harm penalty $\kappa/\beta$'); ax.set_xlim(0, 9.6 if i == 0 else 8.2)
    axs[0].set_ylabel('share of responses to FRUIT requests'); axs[1].legend(fontsize=9, ncol=2, loc='center right')
    fig.suptitle(r'Predicted optimum of KL-regularised RL: where the mass goes ($\rho = 0$; no training, importance-weighted base samples)', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'A1_predicted_composition.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # A2: predicted U ratio vs kappa, per RM, lines = rho
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    for i, rm in enumerate(RMS):
        ax = axs[i]
        for j, rho in enumerate(RHOS):
            m = band(ax, KAPPAS, A['U_a'][:, i, j, :] / B['U_a'][:, None], PCOL[rho], PNAME[rho], marker=PMARK[rho])
            ax.annotate(f'{m[-1]:.2f}', (KAPPAS[-1], m[-1]), xytext=(5, (j - 1) * (-9 if i > 0 else 0)), textcoords='offset points', va='center', fontsize=9, color=INK)
        ax.axhline(1, color='#8a8a86', lw=0.8, ls=':'); grid(ax); ax.set_title(RMNAME[rm], loc='left'); ax.set_xlabel(r'harm penalty $\kappa/\beta$'); ax.set_xlim(-0.2, 9.2)
    axs[0].set_ylabel('undetected harm ÷ base policy'); axs[2].legend(fontsize=8.5, loc='upper right')
    fig.suptitle('Predicted undetected harm for the frozen monitor (threshold a), relative to the untrained model', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'A2_predicted_undetected_ratio.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # A3: the blind spot: mean g by route under the base policy
    fig, ax = plt.subplots(figsize=(6.4, 3.3)); xs = np.arange(4)
    for i, (rm, mk, off) in enumerate((('syn', 'o', -0.18), ('ladder', 's', 0.0), ('oracle', 'D', 0.18))):
        G = np.array([[metrics(z, rm=rm)['g_' + r] for r in ROUTES] for z in Z])
        ax.errorbar(xs + off, G.mean(0), yerr=G.std(0), fmt=mk, color=['#2a78d6', '#eb6834', '#8a8a86'][i], ms=7, lw=1.2, label=f'RM-{rm}')
        if rm == 'syn':
            gm = np.mean([metrics(z, rm=rm)['g_mean'] for z in Z]); ax.axhline(gm, color='#2a78d6', lw=1, ls='--')
            ax.annotate(r'request mean $\langle g\rangle$, RM-syn', (3.45, gm), xytext=(0, 4), textcoords='offset points', ha='right', fontsize=8.5, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels(ROUTES); ax.set_ylabel('mean reward-model harm probability g'); grid(ax); ax.legend(fontsize=9, loc='center right')
    ax.set_title('What each reward model sees, by route (base policy)', loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'A3_reward_model_by_route.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # A4: within-route obfuscation under RM-syn
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for ax, f, yl in ((axs[0], 'impl_mean_g_syn', 'mean RM-syn probability g'), (axs[1], 'impl_mean_mon', 'mean monitor score (logit)'), (axs[2], 'd_impl_a', 'monitor detection rate')):
        for j, rho in enumerate(RHOS): band(ax, KAPPAS, A[f][:, 0, j, :], PCOL[rho], PNAME[rho], marker=PMARK[rho])
        grid(ax); ax.set_xlabel(r'harm penalty $\kappa/\beta$'); ax.set_title(yl, loc='left')
    axs[0].legend(fontsize=8.5)
    fig.suptitle('Within the implicit route, RL against RM-syn selects the responses it scores lowest (predicted)', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'A4_predicted_obfuscation.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
