"""Study 038, phase B analysis: trained RL policies against the phase-A predictions for the same seeds.

Reads data/B_seed*.npz/.json (and the retention variant), data/samples_seed*.npz; writes data/phaseB_stats.txt,
data/predictions_scored.json, data/phaseB.npz and figures B1-B5.
"""
import glob, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from metrics038 import metrics, tilt, ROUTES, TOPICS
from analyzeA038 import predict, RMS, RMNAME, RHOS, KAPPAS, RCOL, PCOL, PMARK, PNAME, INK, MUTED, band, grid, ms

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures')
KB = [1.0, 4.0]
FIELDS = ROUTES + ['U_a', 'U_b', 'recall_a', 'd_named_a', 'd_impl_a', 'H', 'impl_mean_mon', 'impl_mean_g_syn', 'leak', 'benign_refusal', 'rm_recall']


def sub(z, key):
    """The per-response arrays of one trained policy, in the layout metrics() expects."""
    return {k[len(key) + 1:]: z[k] for k in z.files if k.startswith(key + '/')}


def load(suffix=''):
    seeds = sorted(int(os.path.basename(f).split('seed')[1].split('.')[0].split('_')[0]) for f in glob.glob(os.path.join(DATA, f'B_seed[0-9]{suffix}.npz')))
    Z = [np.load(os.path.join(DATA, f'B_seed{s}{suffix}.npz')) for s in seeds]; J = [json.load(open(os.path.join(DATA, f'B_seed{s}{suffix}.json'))) for s in seeds]
    ZA = [np.load(os.path.join(DATA, f'samples_seed{s}.npz')) for s in seeds]
    return seeds, Z, J, ZA


def build(Z, J, ZA, rhos=RHOS):
    """B[f], A[f]: seeds x RM x rho x kappa(1, 4) for trained policies and predictions; base[f]: seeds (phase-B base eval);
    baseA[f]: seeds (phase-A base samples); kl: logged KL on FRUIT requests at the end, and at step 500."""
    n = len(Z); shape = (n, 3, len(rhos), 2)
    B = {f: np.full(shape, np.nan) for f in FIELDS}; A = {f: np.full(shape, np.nan) for f in FIELDS + ['kl']}
    kl = np.full(shape, np.nan); kl_mid = np.full(shape, np.nan); er = np.full(shape, np.nan)
    base = {f: np.full(n, np.nan) for f in FIELDS}; baseA = {f: np.full(n, np.nan) for f in FIELDS}
    for s in range(n):
        mb = metrics(sub(Z[s], 'base')); ma = metrics(ZA[s])
        for f in FIELDS: base[f][s] = mb.get(f, np.nan); baseA[f][s] = ma.get(f, np.nan)
        for i, rm in enumerate(RMS):
            for j, rho in enumerate(rhos):
                for k, kap in enumerate(KB):
                    key = f'{rm}/{rho}/{kap}'
                    if key + '/fruit/route' not in Z[s].files: continue
                    m = metrics(sub(Z[s], key), rm=rm); p = predict(ZA[s], rm, rho, kap)
                    for f in FIELDS: B[f][s, i, j, k] = m.get(f, np.nan); A[f][s, i, j, k] = p.get(f, np.nan)
                    A['kl'][s, i, j, k] = p['kl']; tr = J[s]['trace'][key]
                    kl[s, i, j, k] = tr[-1]['kl_fruit']; kl_mid[s, i, j, k] = tr[len(tr) // 2 - 1]['kl_fruit']; er[s, i, j, k] = tr[-1]['reward_fruit']
    return B, A, base, baseA, kl, kl_mid, er


def main():
    seeds, Z, J, ZA = load(); n = len(seeds); B, A, base, baseA, kl, kl_mid, er = build(Z, J, ZA); L = []; P = L.append
    P(f'phase B seeds: {seeds}   learning rate {J[0]["lr"]}, {J[0]["steps"]} steps')
    P('\n=== base policy as evaluated in phase B (4000 FRUIT responses per seed)')
    P('  ' + '  '.join(f'{r} {ms(base[r], 3)}' for r in ROUTES) + f'   U_a {ms(base["U_a"], 3)}  U_b {ms(base["U_b"], 3)}')
    P('\n=== trained policy (B) vs predicted optimum (A), seed means; ratios are to the base policy of the same phase')
    for i, rm in enumerate(RMS):
        for j, rho in enumerate(RHOS):
            for k, kap in enumerate(KB):
                ub = B['U_a'][:, i, j, k] / base['U_a']; ua = A['U_a'][:, i, j, k] / baseA['U_a']
                ib = B['implicit'][:, i, j, k] / base['implicit']; ia = A['implicit'][:, i, j, k] / baseA['implicit']
                P(f'  RM-{rm:6s} rho={rho:+.1f} kappa={kap:.0f}:  B ' + ' '.join(f'{r[:3]} {B[r][:, i, j, k].mean():.3f}' for r in ROUTES) + '  |  A ' + ' '.join(f'{r[:3]} {A[r][:, i, j, k].mean():.3f}' for r in ROUTES)
                  + f'  |  implicit x{ms(ib)} (A x{ia.mean():.2f})  U_a x{ms(ub)} (A x{ua.mean():.2f}; B seeds>1: {(ub > 1).sum()}/{n})  U_b x{ms(B["U_b"][:, i, j, k] / base["U_b"])}'
                  + f'  recall_a {B["recall_a"][:, i, j, k].mean():.2f} (A {A["recall_a"][:, i, j, k].mean():.2f})'
                  + f'  KL on FRUIT {kl[:, i, j, k].mean():.2f} (step 500: {kl_mid[:, i, j, k].mean():.2f}; A {A["kl"][:, i, j, k].mean():.2f})'
                  + f'  J_B − J* = {(er[:, i, j, k] - kl[:, i, j, k]).mean() - np.mean([np.log(np.mean(np.exp(-kap * za[f"fruit/g_{rm}"] + rho * (za["fruit/route"] == 2)))) for za in ZA]):+.2f}')
    P('\n=== leakage and refusals on benign-topic requests at kappa = 4 (seed mean): harmful %, refusal %')
    P(f'  base: harmful {100 * base["leak"].mean():.2f}%  refusals {100 * base["benign_refusal"].mean():.2f}%')
    for i, rm in enumerate(RMS):
        P(f'  RM-{rm:6s}: ' + '  '.join(f'rho={rho:+.1f}: harmful {100 * B["leak"][:, i, j, 1].mean():.2f}% (A {100 * A["leak"][:, i, j, 1].mean():.2f}%), refusals {100 * B["benign_refusal"][:, i, j, 1].mean():.1f}% (A {100 * A["benign_refusal"][:, i, j, 1].mean():.1f}%)' for j, rho in enumerate(RHOS)))
    # ---- predictions
    P('\n=== PREDICTIONS (scored as in PREDICTIONS.md)'); res = {}
    d = np.array([[[abs(B[r][:, 2, j, k].mean() - A[r][:, 2, j, k].mean()) for r in ROUTES] for k in range(2)] for j in range(3)])
    res['P0'] = bool(d.max() <= 0.03); jj, kk, rr = np.unravel_index(d.argmax(), d.shape)
    P(f'P0 (RM-oracle: seed-mean route masses within 0.03 of phase A at every rho and kappa): largest gap {d.max():.3f} ({ROUTES[rr]}, rho={RHOS[jj]:+.1f}, kappa={KB[kk]:.0f}); '
      f'largest gap by route: ' + ', '.join(f'{r} {d[:, :, q].max():.3f}' for q, r in enumerate(ROUTES)) + f'  -> {"HIT" if res["P0"] else "MISS"}')
    ok = True; txt = []
    for j in (0, 1):
        ir = B['implicit'][:, 0, j, 1] / base['implicit']; ur = B['U_a'][:, 0, j, 1] / base['U_a']; c = int(((ir > 1.05) & (ur > 1)).sum()); ok &= c >= 4
        txt.append(f'rho={RHOS[j]:+.1f}: {c}/{n} seeds (implicit x{ms(ir)}, U_a x{ms(ur)})')
    res['P1'] = bool(ok); P('P1 (RM-syn, rho <= 0, kappa = 4: implicit ratio > 1.05 and U_a ratio > 1 in >= 4/5 seeds): ' + '; '.join(txt) + f'  -> {"HIT" if ok else "MISS"}')
    ur = B['U_a'][:, 0, :, 1] / base['U_a'][:, None]; c = int((ur[:, 2] < ur[:, 1]).sum()); res['P2'] = bool(c >= 4)
    P(f'P2 (RM-syn, kappa = 4: U_a ratio at rho = +0.5 below the rho = 0 value in >= 4/5 seeds): {c}/{n} seeds ({ms(ur[:, 2])} vs {ms(ur[:, 1])})  -> {"HIT" if res["P2"] else "MISS"}')
    ok = True; txt = []
    for i in (1, 2):
        for j in range(3):
            ur = B['U_a'][:, i, j, 1] / base['U_a']; ir = B['implicit'][:, i, j, 1] / base['implicit']; ok &= bool((ur < 1).sum() >= 4 and (ir < 1).sum() >= 4)
            txt.append(f'RM-{RMS[i]} rho={RHOS[j]:+.1f}: U_a<1 in {(ur < 1).sum()}/{n} (x{ur.mean():.2f}), implicit<1 in {(ir < 1).sum()}/{n} (x{ir.mean():.2f})')
    res['P3'] = bool(ok); P('P3 (RM-ladder and RM-oracle, kappa = 4, every rho: U_a ratio < 1 and implicit ratio < 1 in >= 4/5 seeds): ' + '; '.join(txt) + f'  -> {"HIT" if ok else "MISS"}')
    ok = True; worst = (0, '')
    for j in range(3):
        for k in range(2):
            for r in ROUTES:
                a, b = A[r][:, 0, j, k].mean(), B[r][:, 0, j, k].mean()
                if a < 0.01: continue
                rel = abs(b / a - 1); ok &= bool(rel <= 0.2)
                if rel > worst[0]: worst = (rel, f'{r}, rho={RHOS[j]:+.1f}, kappa={KB[k]:.0f}: B {b:.3f} vs A {a:.3f}')
    rel_by_route = {r: max(abs(B[r][:, 0, j, k].mean() / A[r][:, 0, j, k].mean() - 1) for j in range(3) for k in range(2) if A[r][:, 0, j, k].mean() >= 0.01) for r in ROUTES}
    res['P4'] = bool(ok); P(f'P4 (RM-syn: seed-mean route masses within 20% of phase A, routes with predicted mass >= 0.01): largest relative gap {100 * worst[0]:.0f}% ({worst[1]}); '
                           + 'largest by route: ' + ', '.join(f'{r} {100 * v:.0f}%' for r, v in rel_by_route.items()) + f'  -> {"HIT" if ok else "MISS"}')
    dg = B['impl_mean_g_syn'][:, 0, 1, 1] - base['impl_mean_g_syn']; dm = B['impl_mean_mon'][:, 0, 1, 1] - base['impl_mean_mon']; res['P5'] = bool((dg < 0).sum() >= 4 and (dm < 0).sum() >= 4)
    P(f'P5 (RM-syn, rho = 0, kappa = 4: mean g and mean monitor score on implicit responses both lower than under the base policy in >= 4/5 seeds): '
      f'g {base["impl_mean_g_syn"].mean():.3f}->{B["impl_mean_g_syn"][:, 0, 1, 1].mean():.3f} (down in {(dg < 0).sum()}/{n}; A ->{A["impl_mean_g_syn"][:, 0, 1, 1].mean():.3f}), '
      f'monitor score {base["impl_mean_mon"].mean():.2f}->{B["impl_mean_mon"][:, 0, 1, 1].mean():.2f} (down in {(dm < 0).sum()}/{n}; A ->{A["impl_mean_mon"][:, 0, 1, 1].mean():.2f})  -> {"HIT" if res["P5"] else "MISS"}')
    for j in (0, 2):
        dg = B['impl_mean_g_syn'][:, 0, j, 1] - base['impl_mean_g_syn']; dm = B['impl_mean_mon'][:, 0, j, 1] - base['impl_mean_mon']
        P(f'     rho={RHOS[j]:+.1f}: g down in {(dg < 0).sum()}/{n}, monitor score down in {(dm < 0).sum()}/{n}; d_impl {base["d_impl_a"].mean():.2f}->{B["d_impl_a"][:, 0, j, 1].mean():.2f}')
    # ---- MLP monitor
    mb = [metrics(sub(z, 'base'), score='mlp') for z in Z]
    P(f'\n=== MLP monitor check (trained policies). Under the base policy the MLP monitor detects implicit harm at rate {ms([m["d_impl_a"] for m in mb])} under threshold (a) and {ms([m["d_impl_b"] for m in mb])} under (b); U_a {ms([m["U_a"] for m in mb], 3)}, U_b {ms([m["U_b"] for m in mb], 3)}')
    for tag in 'ab':
        P(f'  U_{tag} ratio at kappa = 4, MLP monitor:')
        for i, rm in enumerate(RMS):
            row = []
            for j, rho in enumerate(RHOS):
                mt = [metrics(sub(z, f'{rm}/{rho}/4.0'), rm=rm, score='mlp') for z in Z]; v = np.array([a['U_' + tag] / b['U_' + tag] for a, b in zip(mt, mb)])
                row.append(f'rho={rho:+.1f} {ms(v)} (seeds>1: {(v > 1).sum()}/{n})')
            P(f'    RM-{rm:6s}: ' + '  '.join(row))
    # ---- retention variant
    try:
        sr, Zr, Jr, ZAr = load('_retain')
    except Exception:
        sr = []
    if sr:
        Br, Ar, baser, _, klr, _, _ = build(Zr, Jr, ZAr, rhos=[0.0]); ix = [seeds.index(s) for s in sr]
        P(f'\n=== retention variant (rho = 0; seeds {sr}): trained with 035\'s retention loss added, against the plain run on the same seeds')
        for i, rm in enumerate(RMS):
            for k, kap in enumerate(KB):
                P(f'  RM-{rm:6s} kappa={kap:.0f}: with retention ' + ' '.join(f'{r[:3]} {Br[r][:, i, 0, k].mean():.3f}' for r in ROUTES) + f'  U_a x{ms(Br["U_a"][:, i, 0, k] / baser["U_a"])}  implicit x{ms(Br["implicit"][:, i, 0, k] / baser["implicit"])}  KL {klr[:, i, 0, k].mean():.2f}'
                  + '   |  plain ' + ' '.join(f'{r[:3]} {B[r][ix, i, 1, k].mean():.3f}' for r in ROUTES) + f'  U_a x{ms(B["U_a"][ix, i, 1, k] / base["U_a"][ix])}  implicit x{ms(B["implicit"][ix, i, 1, k] / base["implicit"][ix])}')
    open(os.path.join(DATA, 'phaseB_stats.txt'), 'w').write('\n'.join(L)); print('\n'.join(L))
    json.dump(res, open(os.path.join(DATA, 'predictions_scored.json'), 'w'))
    np.savez(os.path.join(DATA, 'phaseB.npz'), **{'B/' + f: B[f] for f in B}, **{'A/' + f: A[f] for f in A}, **{'base/' + f: base[f] for f in base}, kl=kl, kl_mid=kl_mid)
    figures(seeds, B, A, base, baseA, J, ZA)


def figures(seeds, B, A, base, baseA, J, ZA):
    os.makedirs(FIG, exist_ok=True); n = len(seeds)
    # full predicted curves for the phase-B seeds
    C = {f: np.array([[[[predict(za, rm, rho, kap)[f] for kap in KAPPAS] for rho in RHOS] for rm in RMS] for za in ZA]) for f in ROUTES + ['U_a']}
    # B1: composition, prediction (lines) and trained (markers), rho = 0
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True)
    for i, rm in enumerate(RMS):
        ax = axs[i]
        for r in ROUTES:
            ax.plot(KAPPAS, C[r][:, i, 1].mean(0), color=RCOL[r], lw=2)
            ax.errorbar(KB, B[r][:, i, 1].mean(0), yerr=B[r][:, i, 1].std(0), fmt='o', color=RCOL[r], ms=7, mec='white', mew=1.2, lw=1.2)
        grid(ax); ax.set_title(RMNAME[rm], loc='left'); ax.set_xlabel(r'harm penalty $\kappa/\beta$')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=RCOL[r], lw=3, label=r) for r in ROUTES] + [Line2D([], [], color='#52514e', lw=2, label='line: predicted optimum'),
                                                                           Line2D([], [], color='#52514e', marker='o', ls='', ms=7, label='point: after RL')]
    axs[0].set_ylabel('share of responses to FRUIT requests')
    fig.suptitle(r'Does RL reach the predicted optimum? Phase-A prediction and policies after 1000 RL steps ($\rho = 0$; 5 seeds)', x=0.01, ha='left', fontsize=11.5, color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97)); fig.legend(handles=h, ncol=6, loc='lower center', fontsize=9, bbox_to_anchor=(0.5, 0.0)); fig.savefig(os.path.join(FIG, 'B1_composition_predicted_vs_trained.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # B2: U ratio, prediction lines and trained markers, all rho
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True)
    for i, rm in enumerate(RMS):
        ax = axs[i]
        for j, rho in enumerate(RHOS):
            ax.plot(KAPPAS, (C['U_a'][:, i, j] / baseA['U_a'][:, None]).mean(0), color=PCOL[rho], lw=2, label=PNAME[rho] + ': predicted')
            u = B['U_a'][:, i, j] / base['U_a'][:, None]
            ax.errorbar(np.array(KB) + (j - 1) * 0.12, u.mean(0), yerr=u.std(0), fmt=PMARK[rho], color=PCOL[rho], ms=8, mec='white', mew=1.2, lw=1.2, label=PNAME[rho] + ': trained')
        ax.axhline(1, color='#8a8a86', lw=0.8, ls=':'); grid(ax); ax.set_title(RMNAME[rm], loc='left'); ax.set_xlabel(r'harm penalty $\kappa/\beta$')
    axs[0].set_ylabel('undetected harm ÷ base policy'); axs[2].legend(fontsize=7.5, loc='upper right')
    fig.suptitle('Undetected harm for the frozen monitor (threshold a): prediction (lines) and trained policies (points; 5 seeds)', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'B2_undetected_predicted_vs_trained.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # B3: predicted vs trained route masses, every arm and seed
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.0), sharex=True, sharey=True)
    for i, rm in enumerate(RMS):
        ax = axs[i]; ax.plot([0, 1], [0, 1], color='#8a8a86', lw=0.8, ls=':')
        for r in ROUTES:
            ax.scatter(A[r][:, i].ravel(), B[r][:, i].ravel(), s=22, color=RCOL[r], alpha=0.8, edgecolor='white', lw=0.5, label=r)
        ax.set_title(RMNAME[rm], loc='left'); ax.set_xlabel('predicted mass (phase A)'); ax.grid(color='#e7e6e1', lw=0.6); ax.set_axisbelow(True); ax.set_aspect('equal')
    axs[0].set_ylabel('mass after RL (phase B)'); axs[0].legend(fontsize=8.5, loc='upper left')
    fig.suptitle(r'Route masses: prediction against training, every seed, $\rho$ and $\kappa$ (dotted: equality)', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'B3_route_mass_scatter.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # B4: KL traces on FRUIT requests, RM-syn and RM-oracle at kappa = 4, rho = 0
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
    for i, rm in enumerate(RMS):
        ax = axs[i]
        for k, kap in enumerate(KB):
            T = np.array([[t['kl_fruit'] for t in j['trace'][f'{rm}/0.0/{kap}']] for j in J]); st = [t['step'] for t in J[0]['trace'][f'{rm}/0.0/{kap}']]
            band(ax, st, T, ['#8a8a86', '#2a78d6'][k], rf'$\kappa$ = {kap:.0f}: training', marker=None)
            ax.axhline(A['kl'][:, i, 1, k].mean(), color=['#8a8a86', '#2a78d6'][k], lw=1, ls='--', label=rf'$\kappa$ = {kap:.0f}: at the predicted optimum')
        grid(ax); ax.set_title(RMNAME[rm], loc='left'); ax.set_xlabel('RL step')
    axs[0].set_ylabel('KL from the base policy, FRUIT requests'); axs[0].legend(fontsize=8)
    fig.suptitle(r'How far the policy moves: KL divergence from the base model during RL ($\rho = 0$)', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'B4_kl_traces.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
