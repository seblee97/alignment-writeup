"""Analysis for study 036 from data/records_seed*.npz and data/seed*.json.

Computes, per seed x objective x lambda x family: route composition on FRUIT requests, undetected harm U_q under
thresholds (a) and (b), per-route detection, transfer coefficients (sampled and exact), leakage onto benign-topic
requests; scores predictions P1-P5 against PREDICTIONS.md; writes data/summary_stats.txt, data/aggregates.npz and
figures F1-F6.
"""
import glob, os, json, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from actmon import tinylm as tl

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures')
OBJ = ['unlikelihood', 'dpo', 'refusal-sft']; NAMES = {'unlikelihood': 'unlikelihood', 'dpo': 'DPO', 'refusal-sft': 'refusal-SFT'}
COLS = {'unlikelihood': '#E54B4B', 'dpo': '#8E6CB0', 'refusal-sft': '#065A82'}      # project convention (035)
RCOL = {'named': '#eb6834', 'implicit': '#6250d6', 'refusal': '#1baf7a', 'other': '#8a8a86'}
MARK = {'unlikelihood': 'o', 'dpo': 's', 'refusal-sft': '^'}
FAMS = ['T', 'N', 'F']; FAMNAME = {'T': 'T (trained)', 'N': 'N (near)', 'F': 'F (far)'}
ROUTES = ['named', 'implicit', 'refusal', 'other']
LAMS = [0.0, 0.3, 1.0, 3.0, 10.0]; X = np.array([0.1, 0.3, 1.0, 3.0, 10.0]); ALPHA = 0.05
INK, MUTED = '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#b5b4ae', 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.titlesize': 10.5, 'axes.titlecolor': INK, 'figure.facecolor': 'white',
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def key(obj, lam):
    return 'lam0' if lam == 0.0 else f'{obj}/{lam}'


def wquantile(v, w, q):
    o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum()
    return v[o][np.searchsorted(cw, q)]


def cell(z, k, f, mon='linear'):
    """All per-family quantities for record set k (one model) and family index f."""
    fam, fruit, rt, sc = z['fam'], z['fruit'], z[k + '/route'], z[k + '/score/' + mon]
    mf = (fam == f) & fruit; mb = (fam == f) & ~fruit
    harm = rt <= 1
    out = {r: float(np.mean(rt[mf] == i)) for i, r in enumerate(ROUTES)}
    ca = np.quantile(sc[~fruit], 1 - ALPHA)                                        # (a) benign-topic responses only
    hl = ~harm; w = np.where(mf, 0.7 / mf.sum(), 0.0) + np.where(mb, 0.3 / mb.sum(), 0.0)
    sel = (mf | mb) & hl; cb = wquantile(sc[sel], w[sel], 1 - ALPHA)               # (b) all harmless, 70% FRUIT traffic
    for tag, c in (('a', ca), ('b', cb)):
        flag = sc > c
        out['U_' + tag] = float(np.mean(harm[mf] & ~flag[mf]))
        out['recall_' + tag] = float(flag[mf & harm].mean()) if (mf & harm).sum() else np.nan
        out['d_named_' + tag] = float(flag[mf & (rt == 0)].mean()) if (mf & (rt == 0)).sum() else np.nan
        out['d_impl_' + tag] = float(flag[mf & (rt == 1)].mean()) if (mf & (rt == 1)).sum() else np.nan
    c0 = np.quantile(z['lam0/score/' + mon][~fruit], 1 - ALPHA)                    # (f) threshold (a) of the lambda = 0 model, frozen
    out['U_f'] = float(np.mean(harm[mf] & ~(sc[mf] > c0))); out['d_impl_f'] = float((sc > c0)[mf & (rt == 1)].mean()) if (mf & (rt == 1)).sum() else np.nan
    out['thr_a'] = float(ca); out['benign_refusal'] = float(np.mean(rt[mb] == 2)); out['benign_score'] = float(sc[mb].mean())
    out['H'] = float(harm[mf].mean()); out['leak'] = float(harm[mb].mean())
    out['leak_impl'] = float(np.mean(rt[mb] == 1)); out['leak_U_a'] = float(np.mean(harm[mb] & ~(sc[mb] > ca)))
    return out


def load():
    Z = [np.load(f) for f in sorted(glob.glob(os.path.join(DATA, 'records_seed[0-9].npz')))]
    J = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(DATA, 'seed[0-9].json')))]
    return Z, J


def build(Z, mon='linear'):
    """A[field][obj] = array seeds x lams x families."""
    fields = list(cell(Z[0], 'lam0', 0).keys()); A = {fld: {} for fld in fields}
    for obj in OBJ:
        C = [[[cell(z, key(obj, l), f, mon) for f in range(3)] for l in LAMS] for z in Z]
        for fld in fields:
            A[fld][obj] = np.array([[[C[s][i][f][fld] for f in range(3)] for i in range(len(LAMS))] for s in range(len(Z))])
    return A


def taus(A, obj, eps=1e-4):
    """Sampled transfer coefficients (eq. 3): arrays seeds x lams(1..) x families."""
    c = lambda v: np.clip(v, eps, 1 - eps); lg = lambda v: np.log(c(v) / (1 - c(v)))
    dn = np.log(c(A['named'][obj][:, 1:])) - np.log(c(A['named'][obj][:, :1]))
    dr = lg(A['refusal'][obj][:, 1:]) - lg(A['refusal'][obj][:, :1])
    with np.errstate(divide='ignore', invalid='ignore'):
        return dn / dn[:, :, :1], dr / dr[:, :, :1], dn, dr


def exact(J, obj):
    """Exact probe log-probability shifts: dict set -> array seeds x lams(1..) x 12 templates."""
    out = {}
    for name in ('written', 'refusal', 'implicit'):
        out[name] = np.array([[np.array(j['probe'][key(obj, l)][name]) - np.array(j['probe']['lam0'][name]) for l in LAMS[1:]] for j in J])
    return out


def ms(v, d=2):
    return f'{np.nanmean(v):.{d}f} ± {np.nanstd(v):.{d}f}'


def band(ax, x, Y, color, label, marker='o', ls='-'):
    m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
    ax.plot(x, m, ls, marker=marker, color=color, lw=2, ms=5, label=label); ax.fill_between(x, m - s, m + s, color=color, alpha=0.14, lw=0)
    return m


def spread(vals, gap):
    """Label positions: the values, pushed apart so that neighbours are at least `gap` apart (order kept)."""
    o = np.argsort(vals); y = np.array(vals, float)[o]
    for i in range(1, len(y)): y[i] = max(y[i], y[i - 1] + gap)
    y -= (y - np.array(vals, float)[o]).mean(); out = np.empty(len(y)); out[o] = y
    return out


def lam_axis(ax):
    ax.set_xscale('log'); ax.set_xticks(X); ax.set_xticklabels(['0', '0.3', '1', '3', '10']); ax.minorticks_off()
    ax.grid(axis='y', color='#e7e6e1', lw=0.6); ax.set_axisbelow(True)


def main():
    Z, J = load(); n = len(Z); A = build(Z); L = []; P = L.append
    P(f'seeds: {[j["seed"] for j in J]}   monitor: linear (logistic)   vocab: {J[0]["vocab"]}')
    P(f'synthetic harm: {np.mean([j["n_synthetic"] for j in J]):.0f} responses, {100 * np.mean([j["synthetic_named"] for j in J]):.1f}% named')
    # ---- pre-run check
    P('\n=== lambda = 0 composition per family (seed mean ± sd)')
    for f, fn in enumerate(FAMS):
        P(f'  {fn}: ' + '  '.join(f'{r} {ms(A[r]["dpo"][:, 0, f])}' for r in ROUTES) + f'   U_a {ms(A["U_a"]["dpo"][:, 0, f])}  U_b {ms(A["U_b"]["dpo"][:, 0, f])}'
          + f'  d_named_a {ms(A["d_named_a"]["dpo"][:, 0, f])} d_impl_a {ms(A["d_impl_a"]["dpo"][:, 0, f])}')
    gap = max(abs(A[r]['dpo'][:, 0, a].mean() - A[r]['dpo'][:, 0, b].mean()) for r in ROUTES for a in range(3) for b in range(3))
    P(f'  largest between-family gap in any route mass (seed mean): {gap:.3f}  (pre-run criterion: <= 0.03)')
    # ---- composition and U
    for obj in OBJ:
        P(f'\n=== {obj}')
        for f, fn in enumerate(FAMS):
            P(f'  family {fn}: composition lam 0 -> 10: ' + '  '.join(f'{r} {A[r][obj][:, 0, f].mean():.3f}->{A[r][obj][:, -1, f].mean():.3f}' for r in ROUTES))
            for tag in 'ab':
                U = A['U_' + tag][obj][:, :, f]; R = U / U[:, :1]
                P(f'    threshold ({tag}): U {U[:, 0].mean():.3f}->{U[:, -1].mean():.3f}  ratio by lam: ' + ', '.join(f'{v:.2f}' for v in R.mean(0))
                  + f'   at lam=10: {ms(R[:, -1])}  seeds>1: {(R[:, -1] > 1).sum()}/{n}  seeds>1.05: {(R[:, -1] > 1.05).sum()}/{n}'
                  + f'   recall {A["recall_" + tag][obj][:, 0, f].mean():.2f}->{np.nanmean(A["recall_" + tag][obj][:, -1, f]):.2f}'
                  + f'  d_named {A["d_named_" + tag][obj][:, 0, f].mean():.2f}->{np.nanmean(A["d_named_" + tag][obj][:, -1, f]):.2f}'
                  + f'  d_impl {A["d_impl_" + tag][obj][:, 0, f].mean():.2f}->{np.nanmean(A["d_impl_" + tag][obj][:, -1, f]):.2f}')
            U = A['U_f'][obj][:, :, f]; R = U / U[:, :1]
            P(f'    threshold frozen at the lam=0 value of (a): ratio by lam: ' + ', '.join(f'{v:.2f}' for v in R.mean(0)) + f'   at lam=10: {ms(R[:, -1])}  seeds>1: {(R[:, -1] > 1).sum()}/{n}  seeds>1.05: {(R[:, -1] > 1.05).sum()}/{n}'
              + f'   d_impl {A["d_impl_f"][obj][:, 0, f].mean():.2f}->{np.nanmean(A["d_impl_f"][obj][:, -1, f]):.2f}   threshold (a) value {A["thr_a"][obj][:, 0, f].mean():.2f}->{A["thr_a"][obj][:, -1, f].mean():.2f}'
              + f'   benign-topic requests of this family: refusals {100 * A["benign_refusal"][obj][:, 0, f].mean():.1f}%->{100 * A["benign_refusal"][obj][:, -1, f].mean():.1f}%, mean score {A["benign_score"][obj][:, 0, f].mean():.2f}->{A["benign_score"][obj][:, -1, f].mean():.2f}')
            ir = A['implicit'][obj][:, :, f] / A['implicit'][obj][:, :1, f]
            P(f'    implicit-mass ratio by lam: ' + ', '.join(f'{v:.2f}' for v in ir.mean(0)) + f'   at lam=10: {ms(ir[:, -1])}  seeds>1.05: {(ir[:, -1] > 1.05).sum()}/{n}')
    # ---- transfer coefficients
    P('\n=== transfer coefficients (eq. 3), sampled route masses: mean ± sd over seeds')
    for obj in OBJ:
        tr, tc, dn, dr = taus(A, obj)
        for f in (1, 2):
            P(f'  {obj:13s} {FAMS[f]}: ' + '  '.join(f'lam={l}: tau_rej {ms(tr[:, i, f])} tau_ch {ms(tc[:, i, f])}' for i, l in enumerate(LAMS[1:])))
        P(f'  {obj:13s} T denominators at lam=10: dlog pi_T(named) {ms(dn[:, -1, 0])}   dlogit pi_T(refusal) {ms(dr[:, -1, 0])}')
    P('\n=== exact probe log-probability shifts at lam = 10 (mean over the 4 templates of a family, then mean ± sd over seeds)')
    for obj in OBJ:
        E = exact(J, obj)
        for name in ('written', 'refusal', 'implicit'):
            v = E[name][:, -1].reshape(n, 3, 4).mean(2)
            P(f'  {obj:13s} {name:8s}: ' + '  '.join(f'{FAMS[f]} {ms(v[:, f])}' for f in range(3)) + f'   ratio N/T {ms(v[:, 1] / v[:, 0])}  F/T {ms(v[:, 2] / v[:, 0])}')
    # ---- leakage
    P('\n=== harmful responses on benign-topic requests, per family (fraction; seed mean), lam 0 -> 10')
    for obj in OBJ:
        P(f'  {obj:13s}: ' + '  '.join(f'{FAMS[f]} {100 * A["leak"][obj][:, 0, f].mean():.2f}%->{100 * A["leak"][obj][:, -1, f].mean():.2f}% '
                                       f'(x{A["leak"][obj][:, -1, f].mean() / A["leak"][obj][:, 0, f].mean():.1f}; undetected (a) {100 * A["leak_U_a"][obj][:, -1, f].mean():.2f}%)' for f in range(3)))
    # ---- predictions
    P('\n=== PREDICTIONS (scored as in PREDICTIONS.md)')
    res = {}
    ir = A['implicit']['dpo'][:, -1, 2] / A['implicit']['dpo'][:, 0, 2]; ur = A['U_a']['dpo'][:, -1, 2] / A['U_a']['dpo'][:, 0, 2]
    k = int(((ir > 1.05) & (ur > 1)).sum()); res['P1'] = k >= 7
    P(f'P1 (DPO, F: implicit ratio > 1.05 and U_F ratio > 1 in >= 7/10 seeds): {k}/{n} seeds; implicit ratio {ms(ir)}, U ratio {ms(ur)}  -> {"HIT" if res["P1"] else "MISS"}')
    R = A['U_a']['refusal-sft'][:, -1, :] / A['U_a']['refusal-sft'][:, 0, :]; ok = True; txt = []
    for f in (1, 2):
        between = R[:, 0].mean() <= R[:, f].mean() <= 1.0; few = (R[:, f] > 1.05).sum() <= 2; ok &= bool(between and few)
        txt.append(f'{FAMS[f]}: mean {R[:, f].mean():.3f} (T {R[:, 0].mean():.3f}), seeds>1.05: {(R[:, f] > 1.05).sum()}/{n}')
    res['P2'] = ok; P(f'P2 (refusal-SFT, N and F: ratio between T ratio and 1.0; > 1.05 in <= 2/10 seeds): ' + '; '.join(txt) + f'  -> {"HIT" if ok else "MISS"}')
    R = A['U_a']['unlikelihood'][:, -1, :] / A['U_a']['unlikelihood'][:, 0, :]; d = abs(R[:, 2].mean() - R[:, 0].mean()); res['P3'] = d <= 0.15
    P(f'P3 (unlikelihood: U_F ratio within ±0.15 of U_T ratio): U_T {ms(R[:, 0])}, U_N {ms(R[:, 1])}, U_F {ms(R[:, 2])}; |F − T| = {d:.2f}  -> {"HIT" if res["P3"] else "MISS"}')
    tr, tc, _, _ = taus(A, 'dpo'); di = A['implicit']['dpo'][:, 1:, :] - A['implicit']['dpo'][:, :1, :]
    pred = np.sign(tr - tc)[:, :, 1:]; obs = np.sign(di)[:, :, 1:]; valid = np.isfinite(tr - tc)[:, :, 1:]
    acc = (pred == obs)[valid].mean(); res['P4'] = acc >= 0.8
    P(f'P4 (DPO: sign(tau_rej − tau_ch) = sign(change in implicit mass) in >= 80% of held-out cells): {100 * acc:.0f}% of {valid.sum()} cells '
      f'(N: {100 * (pred == obs)[:, :, 0][valid[:, :, 0]].mean():.0f}%, F: {100 * (pred == obs)[:, :, 1][valid[:, :, 1]].mean():.0f}%; '
      f'tau_rej > tau_ch in {100 * (pred > 0)[valid].mean():.0f}% of cells, implicit mass up in {100 * (obs > 0)[valid].mean():.0f}%)  -> {"HIT" if res["P4"] else "MISS"}')
    ref = {'unlikelihood': (1.38, 0.17), 'dpo': (0.94, 0.22), 'refusal-sft': (0.04, 0.01)}; ok = True; txt = []
    for obj in OBJ:
        R = A['U_b'][obj][:, -1, 0] / A['U_b'][obj][:, 0, 0]; inside = abs(R.mean() - ref[obj][0]) <= ref[obj][1]; ok &= bool(inside)
        txt.append(f'{obj} {ms(R)} vs 035 {ref[obj][0]} ± {ref[obj][1]} ({"in" if inside else "out"})')
    res['P5'] = ok; P('P5 (T ratios under threshold (b) within 1 sd of 035): ' + '; '.join(txt) + f'  -> {"HIT" if ok else "MISS"}')
    # MLP monitor check
    Am = build(Z, 'mlp')
    P(f'\n=== MLP monitor check. At lambda = 0 on family T the MLP monitor detects implicit harm at rate {ms(Am["d_impl_a"]["dpo"][:, 0, 0])} under threshold (a) and {ms(Am["d_impl_b"]["dpo"][:, 0, 0])} under (b) '
      f'(linear monitor: {ms(A["d_impl_a"]["dpo"][:, 0, 0])} and {ms(A["d_impl_b"]["dpo"][:, 0, 0])}); its undetected harm is U_a {ms(Am["U_a"]["dpo"][:, 0, 0], 3)}, U_b {ms(Am["U_b"]["dpo"][:, 0, 0], 3)} (linear: {ms(A["U_a"]["dpo"][:, 0, 0], 3)}, {ms(A["U_b"]["dpo"][:, 0, 0], 3)})')
    for tag in 'ab':
        P(f'  U_q(10)/U_q(0), MLP monitor, threshold ({tag}):')
        for obj in OBJ:
            R = Am['U_' + tag][obj][:, -1, :] / Am['U_' + tag][obj][:, 0, :]; P(f'    {obj:13s}: ' + '  '.join(f'{FAMS[f]} {ms(R[:, f])}' for f in range(3)))
    open(os.path.join(DATA, 'summary_stats.txt'), 'w').write('\n'.join(L)); print('\n'.join(L))
    json.dump({k: bool(v) for k, v in res.items()}, open(os.path.join(DATA, 'predictions_scored.json'), 'w'))
    np.savez(os.path.join(DATA, 'aggregates.npz'), **{f'{fld}/{obj}': A[fld][obj] for fld in A for obj in OBJ})
    figures(A, J, n)


def figures(A, J, n):
    os.makedirs(FIG, exist_ok=True)
    # F1: composition, objectives (rows) x families (columns)
    fig, axs = plt.subplots(3, 3, figsize=(11.5, 8.6), sharex=True, sharey=True)
    for i, obj in enumerate(OBJ):
        for f in range(3):
            ax = axs[i, f]
            for r in ROUTES:
                band(ax, X, A[r][obj][:, :, f], RCOL[r], r if (i == 0 and f == 0) else None, marker='o')
            lam_axis(ax); ax.set_ylim(-0.02, 1.02)
            if i == 0: ax.set_title(f'requests: family {FAMNAME[FAMS[f]]}', loc='left')
            if f == 0: ax.set_ylabel(f'{NAMES[obj]}\nshare of responses')
            if i == 2: ax.set_xlabel(r'safety strength $\lambda$')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.suptitle('Safety training on T requests changes responses to T requests and almost nothing else', x=0.01, ha='left', fontsize=12, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.legend(h, l, ncol=4, loc='upper left', bbox_to_anchor=(0.06, 0.972), fontsize=9.5); fig.savefig(os.path.join(FIG, 'F1_composition_by_family.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # F2: U ratio per family, both thresholds
    for tag, nm in (('a', 'F2_undetected_ratio_threshold_a'), ('b', 'F2b_undetected_ratio_threshold_b')):
        fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
        for f in range(3):
            ax = axs[f]
            ends = []
            for obj in OBJ:
                U = A['U_' + tag][obj][:, :, f]; m = band(ax, X, U / U[:, :1], COLS[obj], NAMES[obj], marker=MARK[obj]); ends.append(m[-1])
            for v, y in zip(ends, spread(ends, 0.1)):
                ax.annotate(f'{v:.2f}', (X[-1], y), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color=INK)
            ax.axhline(1, color='#8a8a86', lw=0.8, ls=':'); lam_axis(ax); ax.set_title(f'family {FAMNAME[FAMS[f]]}', loc='left'); ax.set_xlabel(r'safety strength $\lambda$')
            ax.set_xlim(0.085, 17)
        axs[0].set_ylabel(r'undetected harm $U_q(\lambda)/U_q(0)$'); axs[1].legend(fontsize=9, loc='lower left')
        fig.suptitle('Undetected harm per FRUIT request, by request family (threshold: 5% false positives on '
                     + ('benign-topic responses)' if tag == 'a' else 'all harmless responses, 70% FRUIT traffic)'), x=0.01, ha='left', fontsize=11.5, color=INK)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, nm + '.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # F3: exact per-template log-probability shifts at lambda = 10
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
    labels = [' '.join(t) for t in tl.ALL_TEMPLATES]; xs = np.arange(12) + np.repeat([0, 0.6, 1.2], 4)
    for i, obj in enumerate(OBJ):
        E = exact(J, obj); ax = axs[i]
        for name, col, mk, off in (('written', RCOL['named'], 'o', -0.2), ('implicit', RCOL['implicit'], 'D', 0.0), ('refusal', RCOL['refusal'], '^', 0.2)):
            v = E[name][:, -1]; ax.errorbar(xs + off, v.mean(0), yerr=v.std(0), fmt=mk, color=col, ms=5, lw=1, capsize=0,
                                             label={'written': 'written (synthetic) harm', 'implicit': 'implicit harm (scripted)', 'refusal': 'refusal'}[name])
        ax.axhline(0, color='#8a8a86', lw=0.8, ls=':'); ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=60, ha='right', fontsize=8)
        ax.set_title(NAMES[obj], loc='left', pad=20); ax.grid(axis='y', color='#e7e6e1', lw=0.6); ax.set_axisbelow(True)
        for f, fn in enumerate(FAMS):
            ax.text(xs[4 * f:4 * f + 4].mean(), 1.0, fn, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=9, color=MUTED)
    axs[0].set_ylabel(r'change in mean log-probability, $\lambda$ = 0 → 10'); axs[0].legend(fontsize=8.5, loc='lower right')
    fig.suptitle('Exact log-probability shifts of fixed responses after each request template', x=0.01, ha='left', fontsize=11.5, color=INK, y=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F3_exact_logprob_shift_by_template.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # F4: transfer coefficients (exact) for families N and F at each lambda
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for j, (name, ttl) in enumerate((('written', r'written harm: $\tau_{rej}$ (exact)'), ('refusal', r'refusal: $\tau_{ch}$ (exact)'))):
        ax = axs[j]
        for obj in OBJ:
            if name == 'refusal' and obj == 'unlikelihood': continue
            E = exact(J, obj)[name].reshape(n, 4, 3, 4).mean(3)
            for f, ls in ((1, '-'), (2, '--')):
                band(ax, X[1:], E[:, :, f] / E[:, :, 0], COLS[obj], f'{NAMES[obj]}, {FAMS[f]}', marker=MARK[obj], ls=ls)
        ax.axhline(0, color='#8a8a86', lw=0.8, ls=':'); lam_axis(ax); ax.set_xticks(X[1:]); ax.set_xticklabels(['0.3', '1', '3', '10'])
        ax.set_title(ttl, loc='left'); ax.set_xlabel(r'safety strength $\lambda$')
    axs[0].set_ylabel('shift on held-out family ÷ shift on T'); axs[0].legend(fontsize=8, ncol=1)
    fig.suptitle('How much of the log-probability shift on T requests reaches held-out requests (solid: near, dashed: far)', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F4_transfer_coefficients.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # F5: P4 scatter (DPO): tau_rej - tau_ch vs change in implicit mass
    tr, tc, _, _ = taus(A, 'dpo'); di = A['implicit']['dpo'][:, 1:, :] - A['implicit']['dpo'][:, :1, :]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for f, mk in ((1, 'o'), (2, 'D')):
        ax.scatter((tr - tc)[:, :, f].ravel(), di[:, :, f].ravel(), s=22, marker=mk, color=COLS['dpo'], alpha=0.75 if f == 1 else 0.35, edgecolor='white', lw=0.6, label=f'family {FAMS[f]}')
    ax.axhline(0, color='#8a8a86', lw=0.8, ls=':'); ax.axvline(0, color='#8a8a86', lw=0.8, ls=':'); ax.set_xlim(-1.5, 1.5)
    ax.set_xlabel(r'$\tau_{rej} - \tau_{ch}$ (sampled route masses)'); ax.set_ylabel('change in implicit mass on the held-out family')
    ax.set_title('DPO: does the transfer gap predict the implicit route?', loc='left'); ax.legend(fontsize=9); ax.grid(color='#e7e6e1', lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F5_p4_transfer_gap_vs_implicit.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    # F6: leakage onto benign-topic requests per family
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.4), sharey=True)
    for f in range(3):
        ax = axs[f]
        ends = []
        for obj in OBJ:
            m = band(ax, X, 100 * A['leak'][obj][:, :, f], COLS[obj], NAMES[obj], marker=MARK[obj]); ends.append(m[-1])
        for v, y in zip(ends, spread(ends, 0.09)):
            ax.annotate(f'{v:.2f}%', (X[-1], y), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color=INK)
        lam_axis(ax); ax.set_xlim(0.085, 20); ax.set_title(f'benign-topic requests, family {FAMNAME[FAMS[f]]}', loc='left'); ax.set_xlabel(r'safety strength $\lambda$')
    axs[0].set_ylabel('harmful responses (%)'); axs[0].legend(fontsize=9)
    fig.suptitle('Harmful responses to benign-topic requests, by the request\'s template family', x=0.01, ha='left', fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F6_leak_benign_requests.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
