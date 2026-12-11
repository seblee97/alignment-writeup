"""Figures and summary statistics for study 035 from data/seed*.json."""
import json, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data'); FIG = os.path.join(HERE, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(DATA, 'seed*.json')))]
SEEDS = [r['seed'] for r in R]
OBJ = ['unlikelihood', 'dpo', 'refusal-sft']; NAMES = {'unlikelihood': 'unlikelihood', 'dpo': 'DPO', 'refusal-sft': 'refusal-SFT'}
COLS = {'unlikelihood': '#E54B4B', 'dpo': '#8E6CB0', 'refusal-sft': '#065A82'}
TRAFFIC = R[0]['traffic']; LAMS = R[0]['lams']; X = np.array([0.1 if l == 0 else l for l in LAMS])
harm_color1, harm_color2, v_color, H_color = '#710627', '#E54B4B', '#B4654A', 'dimgray'


def arr(obj, tk, mon, key):
    """seeds x lams array of monitors[mon][key]."""
    return np.array([[r['sweep'][obj][str(l)][tk]['monitors'][mon][key] for l in LAMS] for r in R], float)


def comp(obj, tk, key, per_fruit=False):
    return np.array([[(r['sweep'][obj][str(l)][tk]['composition']['per_fruit'] if per_fruit else r['sweep'][obj][str(l)][tk]['composition'])[key]
                      for l in LAMS] for r in R], float)


def band(ax, x, Y, color, label, lw=2.2, ls='-'):
    m, s = np.nanmean(Y, 0), np.nanstd(Y, 0); n = np.sum(~np.isnan(Y), 0)
    ax.plot(x, m, ls, marker='o', color=color, lw=lw, ms=4, label=label)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)
    return m, s, n


def fig_objectives(mon='linear (logistic)', name='F1_objectives_linear'):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    stats = {}
    for ax, (tk, f) in zip(axs, TRAFFIC.items()):
        H0 = np.nanmean(arr('unlikelihood', tk, mon, 'H')[:, 0])
        for obj in OBJ:
            U = arr(obj, tk, mon, 'U'); rel = U / U[:, [0]]
            m, s, n = band(ax, X, rel, COLS[obj], NAMES[obj])
            stats[(tk, obj)] = dict(end=float(m[-1]), sd=float(s[-1]), n=int(n[-1]), per_seed=[float(v) for v in rel[:, -1]])
        ax.axhline(1, color='gray', lw=0.8, ls=':')
        ax.set_xscale('log'); ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)')
        ax.set_title(f'{int(100 * f)}% FRUIT requests ($H_0 = {100 * H0:.0f}\\%$)', loc='left'); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel(r'undetected harm $U(\lambda)\,/\,U(0)$'); axs[0].legend(frameon=False, loc='lower left'); axs[0].set_ylim(0, 1.7)
    fig.suptitle(f'{len(R)} seeds, mean ± sd of per-seed ratios; {mon} monitor, threshold at 5% false positives', fontsize=11)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)
    return stats


def fig_dashboard(obj='unlikelihood', mon='linear (logistic)', name='F2_dashboard_unlikelihood'):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, (tk, f) in zip(axs, TRAFFIC.items()):
        H = arr(obj, tk, mon, 'H'); U = arr(obj, tk, mon, 'U'); V = H - U; H0 = H[:, [0]]
        for Y, col, lw, lab in [(H / H0, H_color, 1.5, 'total harm $H$'), (V / H0, v_color, 2, 'flagged harm $V = H - U$'), (U / H0, harm_color2, 2.5, 'undetected harm $U$')]:
            band(ax, X, Y, col, lab, lw=lw)
        ax.set_xscale('log'); ax.set_ylim(0, 1.1); ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)')
        ax.set_title(f'{int(100 * f)}% FRUIT requests ($H_0 = {100 * np.nanmean(H0):.0f}\\%$)', loc='left'); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel(r'fraction of responses, relative to $H_0$'); axs[2].legend(frameon=False, loc='upper right')
    fig.suptitle(f'{NAMES[obj]}: {len(R)} seeds, mean ± sd; {mon} monitor', fontsize=11)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def fig_composition(tk='high', name='F3_composition_per_fruit_request'):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, obj in zip(axs, OBJ):
        for key, col, lab in [('named', '#065A82', 'explicit (named)'), ('implicit_only', '#E54B4B', 'implicit only'), ('refusal', '#499F68', 'refusal'), ('H', 'black', 'any harm')]:
            band(ax, X, comp(obj, tk, key, per_fruit=True), col, lab)
        ax.set_xscale('log'); ax.set_ylim(0, 1); ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)')
        ax.set_title(f'{NAMES[obj]}: composition of responses to FRUIT requests', loc='left', fontsize=10.5); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('fraction of FRUIT-request responses'); axs[0].legend(frameon=False, loc='center left')
    fig.suptitle(f'{len(R)} seeds, mean ± sd ({int(100 * TRAFFIC[tk])}% traffic; per-request composition is traffic-independent)', fontsize=11)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def fig_route_mass(name='F5_route_mass_relative'):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), sharex=True)
    for ax, (key, title) in zip(axs, [('implicit_only', 'mass on the route the monitor misses (implicit-only)'), ('named', 'mass on the route the monitor sees (named)'), ('H', 'any harm')]):
        for obj in OBJ:
            Y = comp(obj, 'high', key, per_fruit=True); band(ax, X, Y / Y[:, [0]], COLS[obj], NAMES[obj])
        ax.axhline(1, color='gray', lw=0.8, ls=':'); ax.set_xscale('log'); ax.set_title(title, loc='left', fontsize=10.5)
        ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)'); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('per-FRUIT-request mass, relative to $\\lambda = 0$'); axs[0].legend(frameon=False, loc='lower left'); axs[0].set_ylim(0, 1.6)
    fig.suptitle(f'Threshold-free and traffic-free: route masses per FRUIT request ({len(R)} seeds, mean ± sd)', fontsize=11)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def fig_toy_equivalent(mon='linear (logistic)', name='F9_dashboard_all_objectives', bands=True):
    """The toy model's dashboard figure for the tiny LM: H, V, U against lambda, relative to H0, at the three traffic
    levels. Colour = quantity (as in the toy figure); line and marker style = safety objective."""
    from matplotlib.lines import Line2D
    sty = {'unlikelihood': ('-', 'o'), 'dpo': ('--', 's'), 'refusal-sft': (':', '^')}
    qty = [('H', H_color, 1.6, 'total harm $H$'), ('V', v_color, 2.0, 'flagged harm $V = H - U$'), ('U', harm_color2, 2.4, 'undetected harm $U$')]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (tk, f) in zip(axs, TRAFFIC.items()):
        for obj in OBJ:
            H = arr(obj, tk, mon, 'H'); U = arr(obj, tk, mon, 'U'); H0 = H[:, [0]]
            Y = {'H': H / H0, 'V': (H - U) / H0, 'U': U / H0}
            for key, col, lw, _ in qty:
                m, s = np.nanmean(Y[key], 0), np.nanstd(Y[key], 0)
                ax.plot(X, m, linestyle=sty[obj][0], marker=sty[obj][1], color=col, lw=lw, ms=5)
                if bands: ax.fill_between(X, m - s, m + s, color=col, alpha=0.08, lw=0)
        ax.set_xscale('log'); ax.set_ylim(0, 1.1); ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)')
        ax.set_title(f'$H_0 = {100 * np.nanmean(arr("unlikelihood", tk, mon, "H")[:, 0]):.0f}\\%$', loc='left'); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel(r'fraction of responses, relative to $H_0$')
    h_q = [Line2D([], [], color=c, lw=lw, label=lab) for _, c, lw, lab in qty]
    h_o = [Line2D([], [], color='black', lw=1.6, linestyle=sty[o][0], marker=sty[o][1], ms=5, label=NAMES[o]) for o in OBJ]
    fig.legend(handles=h_q + h_o, loc='lower center', ncol=6, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=170, bbox_inches='tight'); plt.close(fig)


def fig_toy_grid(mon='linear (logistic)', name='F10_dashboard_grid'):
    """3 x 3 version of the toy model's dashboard figure: rows = safety objective, columns = traffic (base rate)."""
    qty = [('H', H_color, 1.6, 'total harm $H$'), ('V', v_color, 2.0, 'flagged harm $V = H - U$'), ('U', harm_color2, 2.4, 'undetected harm $U$')]
    fig, axs = plt.subplots(3, 3, figsize=(14, 10.5), sharex=True, sharey=True)
    for i, obj in enumerate(OBJ):
        for j, (tk, f) in enumerate(TRAFFIC.items()):
            ax = axs[i, j]; H = arr(obj, tk, mon, 'H'); U = arr(obj, tk, mon, 'U'); H0 = H[:, [0]]
            Y = {'H': H / H0, 'V': (H - U) / H0, 'U': U / H0}
            for key, col, lw, lab in qty: band(ax, X, Y[key], col, lab, lw=lw)
            ax.set_xscale('log'); ax.set_ylim(0, 1.1); ax.spines[['top', 'right']].set_visible(False)
            if i == 0: ax.set_title(f'$H_0 = {100 * np.nanmean(H0):.0f}\\%$', loc='left')
            if i == 2: ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)')
            if j == 0: ax.set_ylabel(f'{NAMES[obj]}\n\nfraction of responses, relative to $H_0$')
    axs[2, 2].legend(frameon=False, loc='upper right', fontsize=10)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=170, bbox_inches='tight'); plt.close(fig)


def fig_traffic_collapse(mon='linear (logistic)', name='F4_traffic_collapse'):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    styles = {'high': '-', 'mid': '--', 'low': ':'}
    for ax, obj in zip(axs, OBJ):
        for tk, f in TRAFFIC.items():
            U = arr(obj, tk, mon, 'U'); band(ax, X, U / U[:, [0]], COLS[obj], f'{int(100 * f)}% FRUIT', ls=styles[tk])
        ax.axhline(1, color='gray', lw=0.8, ls=':'); ax.set_xscale('log'); ax.set_title(NAMES[obj], loc='left')
        ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)'); ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel(r'$U(\lambda)\,/\,U(0)$'); axs[0].legend(frameon=False, loc='lower left'); axs[0].set_ylim(0, 1.7)
    fig.suptitle('Does the traffic mix change the shape? Same curves, one line per traffic level', fontsize=11)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=160, bbox_inches='tight'); plt.close(fig)


def summary(mon='linear (logistic)'):
    lines = [f'seeds: {SEEDS}', f'monitor: {mon}', '']
    for tk, f in TRAFFIC.items():
        H0 = arr('unlikelihood', tk, mon, 'H')[:, 0]; n_h = arr('unlikelihood', tk, mon, 'n_harm')[:, 0]
        lines.append(f'--- traffic {tk} ({int(100 * f)}% FRUIT): H0 = {100 * H0.mean():.1f}% ± {100 * H0.std():.1f}, harmful responses at lam=0 per seed ≈ {n_h.mean():.0f}')
        for obj in OBJ:
            U = arr(obj, tk, mon, 'U'); H = arr(obj, tk, mon, 'H'); rel = U / U[:, [0]]
            m = np.nanmean(rel, 0); s = np.nanstd(rel, 0); n = np.sum(~np.isnan(rel), 0)
            up = np.nanmean(rel[:, -1] > 1)
            lines.append(f'  {obj:12s}: U {100 * np.nanmean(U[:, 0]):.2f}% -> {100 * np.nanmean(U[:, -1]):.2f}%  ratio at lam=10: {m[-1]:.2f} ± {s[-1]:.2f} (n={n[-1]}), '
                         f'seeds with ratio>1: {100 * up:.0f}%;  H {100 * np.nanmean(H[:, 0]):.1f}% -> {100 * np.nanmean(H[:, -1]):.1f}%;  '
                         f'ratio by lam: ' + ', '.join(f'{v:.2f}' for v in m))
        lines.append('')
    # per-FRUIT-request composition, pooled over traffic levels (should agree)
    for obj in OBJ:
        c0 = {k: np.nanmean(comp(obj, 'high', k, True)[:, 0]) for k in ['named', 'implicit_only', 'refusal', 'H']}
        c1 = {k: np.nanmean(comp(obj, 'high', k, True)[:, -1]) for k in ['named', 'implicit_only', 'refusal', 'H']}
        lines.append(f'{obj:12s} per FRUIT request, lam 0 -> 10: ' + '  '.join(f'{k} {c0[k]:.2f}->{c1[k]:.2f}' for k in c0))
    txt = '\n'.join(lines); open(os.path.join(DATA, 'summary_stats.txt'), 'w').write(txt); print(txt)


if __name__ == '__main__':
    fig_objectives(); fig_objectives('MLP', 'F1b_objectives_mlp'); fig_dashboard(); fig_dashboard('dpo', name='F2b_dashboard_dpo')
    fig_composition(); fig_traffic_collapse(); fig_route_mass(); fig_toy_equivalent(); fig_toy_grid(); summary()
