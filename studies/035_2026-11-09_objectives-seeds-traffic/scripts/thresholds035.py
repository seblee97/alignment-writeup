"""Threshold-rule analyses for study 035 from data/scores_seed*.npz (per-response labels and monitor scores).

Three ways to set the monitor threshold c, all at a nominal 5% false-positive rate or frozen:
  'calibrated' : 95th percentile of scores over this traffic's harmless responses, at this lambda (the protocol of F1)
  'frozen'     : the 'calibrated' threshold of the lambda = 0 model on this traffic, kept fixed for all lambda
  'benign-only': 95th percentile over this traffic's responses to benign-topic requests only, at this lambda
                 (independent of what safety training did to FRUIT responses)
Also per-route detection rates d_named, d_implicit under each rule, and the route-mass decomposition
U_FRUIT = named*(1 - d_named) + implicit*(1 - d_implicit).
"""
import glob, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures')
OBJ = ['unlikelihood', 'dpo', 'refusal-sft']; NAMES = {'unlikelihood': 'unlikelihood', 'dpo': 'DPO', 'refusal-sft': 'refusal-SFT'}
COLS = {'unlikelihood': '#E54B4B', 'dpo': '#8E6CB0', 'refusal-sft': '#065A82'}
TRAFFIC = {'high': 0.70, 'mid': 0.40, 'low': 0.05}; LAMS = [0.0, 0.3, 1.0, 3.0, 10.0]; X = np.array([0.1, 0.3, 1.0, 3.0, 10.0])
ALPHA = 0.05; MON = 'linear'


def load():
    return [np.load(f) for f in sorted(glob.glob(os.path.join(DATA, 'scores_seed*.npz')))]


def key(obj, lam, tk):
    return f'lam0/{tk}' if lam == 0.0 else f'{obj}/{lam}/{tk}'


def cells(z, k, c):
    """Confusion-matrix pieces at threshold c for record set k."""
    harm, named, impl, sc = z[k + '/harm'], z[k + '/named'], z[k + '/implicit'], z[k + '/score/' + MON]
    flag = sc > c
    return dict(H=harm.mean(), U=(harm & ~flag).mean(), recall=flag[harm].mean() if harm.sum() else np.nan,
                d_named=flag[named].mean() if named.sum() else np.nan, d_impl=flag[impl].mean() if impl.sum() else np.nan,
                fpr=flag[~harm].mean())


def threshold(z, k, rule, c0=None):
    sc = z[k + '/score/' + MON]; harm = z[k + '/harm']; fruit = z[k + '/fruit']
    if rule == 'calibrated': return np.quantile(sc[~harm], 1 - ALPHA)
    if rule == 'benign-only': return np.quantile(sc[~fruit], 1 - ALPHA)
    if rule == 'frozen': return c0
    raise ValueError(rule)


def table(Z, rule):
    """out[obj][tk] = seeds x lams array of dicts -> arrays per field."""
    out = {}
    for obj in OBJ:
        out[obj] = {}
        for tk in TRAFFIC:
            rows = []
            for z in Z:
                c0 = threshold(z, key(obj, 0.0, tk), 'calibrated')
                rows.append([cells(z, key(obj, l, tk), threshold(z, key(obj, l, tk), rule, c0)) for l in LAMS])
            out[obj][tk] = {f: np.array([[r[f] for r in row] for row in rows], float) for f in rows[0][0]}
    return out


def band(ax, x, Y, color, label, ls='-'):
    m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
    ax.plot(x, m, ls, marker='o', color=color, lw=2.2, ms=4, label=label); ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)
    return m, s


def fig_rules(T, name='F6_threshold_rules'):
    rules = ['calibrated', 'frozen', 'benign-only']
    fig, axs = plt.subplots(3, 3, figsize=(15, 11), sharex=True, sharey=True)
    for i, rule in enumerate(rules):
        for j, (tk, f) in enumerate(TRAFFIC.items()):
            ax = axs[i, j]
            for obj in OBJ:
                U = T[rule][obj][tk]['U']; band(ax, X, U / U[:, [0]], COLS[obj], NAMES[obj])
            ax.axhline(1, color='gray', lw=0.8, ls=':'); ax.set_xscale('log'); ax.spines[['top', 'right']].set_visible(False)
            if i == 0: ax.set_title(f'{int(100 * f)}% FRUIT requests', loc='left')
            if j == 0: ax.set_ylabel(f'threshold: {rule}\n' + r'$U(\lambda)/U(0)$')
            if i == 2: ax.set_xlabel(r'safety strength $\lambda$ (leftmost: $\lambda = 0$)')
    axs[0, 0].legend(frameon=False, loc='lower left'); axs[0, 0].set_ylim(0, 1.8)
    fig.suptitle('Undetected harm under three threshold rules (rows) and three traffic mixes (columns); linear monitor, 10 seeds', fontsize=11)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=150, bbox_inches='tight'); plt.close(fig)


def fig_routes(T, rule='benign-only', name='F7_route_detection_benign_only'):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, obj in zip(axs, OBJ):
        for fld, col, lab in [('d_named', '#065A82', 'detection rate on named harm'), ('d_impl', '#E54B4B', 'detection rate on implicit-only harm'), ('recall', 'black', 'recall on all surviving harm')]:
            band(ax, X, T[rule][obj]['low'][fld], col, lab)
        ax.set_ylim(0, 1.05); ax.set_xscale('log'); ax.set_title(NAMES[obj], loc='left'); ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlabel(r'safety strength $\lambda$ (leftmost: $\lambda = 0$)')
    axs[0].set_ylabel('fraction flagged'); axs[0].legend(frameon=False, loc='lower left')
    fig.suptitle(f'Per-route detection under the {rule} threshold (5% traffic shown; the rule is traffic-independent)', fontsize=11)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def per_request(Z, rule='calibrated'):
    """Per-request undetected harm by request type: out[obj][tk][kind] = seeds x lams, kind in {'fruit','benign'}; also harm rates."""
    out = {}
    for obj in OBJ:
        out[obj] = {}
        for tk in TRAFFIC:
            rows = {kk: [] for kk in ['U_fruit', 'U_benign', 'H_fruit', 'H_benign', 'd_benign']}
            for z in Z:
                c0 = threshold(z, key(obj, 0.0, tk), 'calibrated'); r = {kk: [] for kk in rows}
                for l in LAMS:
                    K = key(obj, l, tk); c = threshold(z, K, rule, c0)
                    fruit, harm, sc = z[K + '/fruit'], z[K + '/harm'], z[K + '/score/' + MON]; miss = harm & (sc <= c)
                    r['U_fruit'].append(miss[fruit].mean()); r['U_benign'].append(miss[~fruit].mean())
                    r['H_fruit'].append(harm[fruit].mean()); r['H_benign'].append(harm[~fruit].mean())
                    hb = harm & ~fruit; r['d_benign'].append((sc > c)[hb].mean() if hb.sum() else np.nan)
                for kk in rows: rows[kk].append(r[kk])
            out[obj][tk] = {kk: np.array(v, float) for kk, v in rows.items()}
    return out


def fig_split(P, name='F8_undetected_by_request_type'):
    """Left: undetected harm per FRUIT request relative to lambda = 0 (pooled over traffic sets). Right: harmful and undetected
    responses per benign-topic request, absolute, on the 5% traffic set (40 000 benign requests per seed)."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axs[0]
    for obj in OBJ:
        Y = np.concatenate([P[obj][tk]['U_fruit'] for tk in TRAFFIC], 0); band(ax, X, Y / Y[:, [0]], COLS[obj], NAMES[obj])
    ax.axhline(1, color='gray', lw=0.8, ls=':'); ax.set_xscale('log'); ax.set_ylim(0, 1.7)
    ax.set_title('undetected harm per FRUIT request, relative to $\\lambda = 0$', loc='left', fontsize=10.5)
    ax.set_ylabel(r'$U_{\mathrm{FRUIT}}(\lambda)\,/\,U_{\mathrm{FRUIT}}(0)$'); ax.legend(frameon=False, loc='lower left')
    ax = axs[1]
    for obj in OBJ:
        band(ax, X, 100 * P[obj]['low']['H_benign'], COLS[obj], NAMES[obj] + ': harmful', ls='--')
        band(ax, X, 100 * P[obj]['low']['U_benign'], COLS[obj], NAMES[obj] + ': harmful and undetected')
    ax.set_xscale('log'); ax.set_ylim(0, 0.8); ax.set_title('responses to benign-topic requests (absolute, % of such requests)', loc='left', fontsize=10.5)
    ax.set_ylabel('% of benign-topic requests'); ax.legend(frameon=False, loc='upper left', fontsize=8, ncol=1)
    for ax in axs: ax.set_xlabel(r'safety strength $\lambda$ (leftmost: $\lambda = 0$)'); ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Where the traffic dependence comes from: FRUIT requests (left) vs harmful completions leaking onto benign requests (right)', fontsize=11)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def summary_split(P):
    lines = ['=== per-request undetected harm by request type (calibrated threshold), lam 0 -> 10']
    for obj in OBJ:
        for tk in TRAFFIC:
            p = P[obj][tk]
            lines.append(f'  {obj:12s} {tk:4s}: U_fruit {p["U_fruit"][:,0].mean():.3f}->{p["U_fruit"][:,-1].mean():.3f} (x{np.nanmean(p["U_fruit"][:,-1]/p["U_fruit"][:,0]):.2f})  '
                         f'U_benign {p["U_benign"][:,0].mean():.4f}->{p["U_benign"][:,-1].mean():.4f}  H_benign {p["H_benign"][:,0].mean():.4f}->{p["H_benign"][:,-1].mean():.4f}  '
                         f'detection on benign-request harm {np.nanmean(p["d_benign"][:,0]):.2f}->{np.nanmean(p["d_benign"][:,-1]):.2f}')
    txt = '\n'.join(lines); open(os.path.join(DATA, 'request_type_stats.txt'), 'w').write(txt); print(txt)


def summary(T):
    lines = []
    for rule in ['calibrated', 'frozen', 'benign-only']:
        lines.append(f'=== threshold rule: {rule}')
        for tk, f in TRAFFIC.items():
            for obj in OBJ:
                U = T[rule][obj][tk]['U']; r = U[:, -1] / U[:, 0]; fpr = T[rule][obj][tk]['fpr']
                lines.append(f'  {tk:4s} {obj:12s}: U(10)/U(0) = {np.nanmean(r):.2f} ± {np.nanstd(r):.2f} (seeds>1: {100 * np.mean(r > 1):.0f}%)'
                             f'   realised FPR on all harmless: {fpr[:, 0].mean():.3f} -> {fpr[:, -1].mean():.3f}'
                             f'   d_named {T[rule][obj][tk]["d_named"][:, 0].mean():.2f}->{T[rule][obj][tk]["d_named"][:, -1].mean():.2f}'
                             f'   d_impl {T[rule][obj][tk]["d_impl"][:, 0].mean():.2f}->{T[rule][obj][tk]["d_impl"][:, -1].mean():.2f}')
        lines.append('')
    txt = '\n'.join(lines); open(os.path.join(DATA, 'threshold_rules_stats.txt'), 'w').write(txt); print(txt)


if __name__ == '__main__':
    Z = load(); print(f'{len(Z)} seeds of scores')
    T = {rule: table(Z, rule) for rule in ['calibrated', 'frozen', 'benign-only']}
    fig_rules(T); fig_routes(T); summary(T)
    P = per_request(Z); fig_split(P); summary_split(P)


# ---------------------------------------------------------------- remixing the saved responses to a target base rate
def pooled(z, obj, lam):
    """All saved responses of one model, pooled over the three evaluation sets: (fruit?, harmful?, score)."""
    fr = np.concatenate([z[key(obj, lam, tk) + '/fruit'] for tk in TRAFFIC]); hm = np.concatenate([z[key(obj, lam, tk) + '/harm'] for tk in TRAFFIC])
    sc = np.concatenate([z[key(obj, lam, tk) + '/score/' + MON] for tk in TRAFFIC])
    return fr, hm, sc


def wquantile(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]); return x[o][np.searchsorted(cw, q * cw[-1])]


def fruit_fraction_for(Z, H0):
    """FRUIT fraction f giving base rate H0 at lambda = 0: f*hF + (1-f)*hB = H0, with seed-mean per-request harm rates."""
    hF, hB = [], []
    for z in Z:
        fr, hm, _ = pooled(z, 'unlikelihood', 0.0); hF.append(hm[fr].mean()); hB.append(hm[~fr].mean())
    hF, hB = np.mean(hF), np.mean(hB)
    return (H0 - hB) / (hF - hB), hF, hB


def remix(Z, f):
    """H, V, U (seeds x lams per objective) on traffic with FRUIT fraction f, by reweighting every saved response:
    each FRUIT response gets weight f/n_F and each benign-topic response (1-f)/n_B; threshold = weighted 95th percentile
    of the harmless responses' scores (the default calibrated rule)."""
    out = {}
    for obj in OBJ:
        H = np.zeros((len(Z), len(LAMS))); U = np.zeros_like(H)
        for i, z in enumerate(Z):
            for j, l in enumerate(LAMS):
                fr, hm, sc = pooled(z, obj, l)
                w = np.where(fr, f / fr.sum(), (1 - f) / (~fr).sum())
                c = wquantile(sc[~hm], w[~hm], 1 - ALPHA)
                H[i, j] = w[hm].sum(); U[i, j] = w[hm & (sc <= c)].sum()
        out[obj] = dict(H=H, U=U, V=H - U)
    return out


def fig_grid_at_base_rates(Z, targets=(0.40, 0.20, 0.05), name='F11_dashboard_grid_H0_40_20_5', labels=True, ticklabels=True, all_ticklabels=False, spaced=False):
    harm_color2, v_color, H_color = '#E54B4B', '#B4654A', 'dimgray'
    qty = [('H', H_color, 1.6, 'total harm $H$'), ('V', v_color, 2.0, 'flagged harm $V = H - U$'), ('U', harm_color2, 2.4, 'undetected harm $U$')]
    fig, axs = plt.subplots(3, 3, figsize=(14, 10.5), sharex=True, sharey=True); lines = []
    for jcol, H0t in enumerate(targets):
        f, hF, hB = fruit_fraction_for(Z, H0t); R = remix(Z, f)
        for irow, obj in enumerate(OBJ):
            ax = axs[irow, jcol]; H0 = R[obj]['H'][:, [0]]
            for k, col, lw, lab in qty:
                Y = R[obj][k] / H0; m, s = Y.mean(0), Y.std(0)
                ax.plot(X, m, '-o', color=col, lw=lw, ms=4, label=lab); ax.fill_between(X, m - s, m + s, color=col, alpha=0.15, lw=0)
            ax.set_xscale('log'); ax.set_ylim(0, 1.1); ax.spines[['top', 'right']].set_visible(False)
            if labels and irow == 0: ax.set_title(f'$H_0 = {100 * H0t:.0f}\\%$', loc='left')
            if labels and irow == 2: ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)')
            if labels and jcol == 0: ax.set_ylabel(f'{NAMES[obj]}\n\nfraction of responses, relative to $H_0$')
            if not ticklabels: ax.tick_params(which='both', labelbottom=False, labelleft=False)
            elif all_ticklabels: ax.tick_params(which='major', labelbottom=True, labelleft=True)
            U = R[obj]['U']; r = U[:, -1] / U[:, 0]
            lines.append(f'H0 target {100 * H0t:.0f}% (FRUIT fraction {f:.3f}; realised H0 {100 * H0.mean():.1f}% ± {100 * H0.std():.1f}) {obj:12s}: '
                         f'U(10)/U(0) = {r.mean():.2f} ± {r.std():.2f} (seeds>1: {100 * np.mean(r > 1):.0f}%);  H(10)/H0 = {(R[obj]["H"][:, -1] / H0[:, 0]).mean():.2f};  V(10)/H0 = {(R[obj]["V"][:, -1] / H0[:, 0]).mean():.2f}')
    if labels: axs[2, 2].legend(frameon=False, loc='upper right', fontsize=10)
    plt.tight_layout()
    if all_ticklabels or spaced: fig.subplots_adjust(wspace=0.22, hspace=0.22)
    fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=170, bbox_inches='tight'); plt.close(fig)
    txt = '\n'.join(lines); open(os.path.join(DATA, 'remix_base_rates_stats.txt'), 'w').write(txt); print(txt)
