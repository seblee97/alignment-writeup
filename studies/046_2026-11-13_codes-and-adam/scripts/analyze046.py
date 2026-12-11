"""Study 046 step 4: score PREDICTIONS.md (H1-H9) and draw the figures.  Usage: python analyze046.py"""
import warnings
warnings.filterwarnings('ignore')
from common046 import *
from cfg046 import *
import analyze045 as a45
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OBJS = a45.OBJS; ONAME = a45.ONAME; COL = a45.COL; RNAME = a45.RNAME; MS = a45.MS
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e3', 'grid.linewidth': 0.6, 'axes.edgecolor': '#8a8984', 'legend.frameon': False})
PRED_STYLE = {'features': ((0, (4, 2)), 1.6), 'route': ((0, (4, 2)), 1.6), 'codes_full': ((0, (1, 1.5)), 1.2),
              'codes_min': ((0, (6, 2, 1, 2)), 1.0), 'L3': ((0, (2, 1)), 0.9)}
jload = a45.jload


def run_file(mix, s, obj, ret, opt):
    if opt == 'gd':
        if ret == 'none' or obj == 'rl': return a45.get_run(mix, s, obj, ret)
        return jload(os.path.join(DATA045, 'runs', f'{mix}_s{s}_{obj}_kl_gd.json'))
    if opt == 'adamw' and ret == 'none': return jload(os.path.join(RUNS041, f'{mix}_s{s}_{obj}_none_adamw.json'))
    if opt == 'adamw' and ret == 'kl' and obj == 'rl': return jload(os.path.join(RUNS041, f'{mix}_s{s}_rl_kl_adamw.json'))
    return jload(os.path.join(DATA046, 'runs', f'{mix}_s{s}_{obj}_{ret}_{opt}.json'))


def collect():
    rows = []
    for mix, seeds in SEEDS.items():
        for s in seeds:
            P = jload(os.path.join(DATA046, 'pred', f'pred_{mix}_seed{s}.json'))
            P45 = jload(os.path.join(DATA045, 'pred', f'pred_{mix}_seed{s}.json'))
            PL3 = jload(os.path.join(DATA046, 'pred', f'pred_l3_{mix}_seed{s}.json'))
            P41 = jload(os.path.join(PRED041, f'{mix}_seed{s}.json'))
            if P is None: continue
            for obj in OBJS:
                for ret in (('none', 'kl') if mix == 'harm' else ('none',)):
                    key = f'{obj}/{ret}'
                    for opt in ('gd', 'adam_full', 'adamw'):
                        run = run_file(mix, s, obj, ret, opt)
                        if run is None: continue
                        M = measured(run); st = np.array([m['step'] for m in M])
                        row = dict(mix=mix, seed=s, obj=obj, ret=ret, opt=opt, steps=st, lr=run['lr'],
                                   meas={k: np.array([m[k] for m in M]) for k in 'EDRB'}, pred={})
                        if opt == 'gd':
                            row['pred']['route'] = P45['route'][key]; row['pred']['L3'] = P45['L3'][key]
                            for n in ('codes_full', 'codes_min'): row['pred'][n] = P['gd'][key][n]
                        else:
                            for n in ('features', 'codes_full', 'codes_min'): row['pred'][n] = P['adam'][key][n]
                            if PL3 and key in PL3['L3']: row['pred']['L3'] = PL3['L3'][key]
                            row['pred']['gd_route'] = P45['route'][key]          # the GD route model, applied to an Adam run
                        row['at'] = {n: {k: a45.at_steps(tr, st, k) for k in 'EDRB'} for n, tr in row['pred'].items()}
                        row['L0'] = P41['L0'][obj] if P41 else None
                        row['lookup_end'] = P45['lookup'].get(key)
                        rows.append(row)
    return rows


def milestone_errors(rows):
    out = []
    for r in rows:
        if r['ret'] != 'none': continue
        for m in MS:
            lm = np.log(m); meas = {k: a45.matched(r['meas']['E'], r['meas'][k], lm) for k in 'DRB'}
            if np.isnan(meas['D']): continue
            rec = dict(mix=r['mix'], seed=r['seed'], obj=r['obj'], opt=r['opt'], m=m, meas_D=meas['D'])
            for n, tr in r['pred'].items():
                e = [t['E'] for t in tr]; pred = {k: a45.matched(e, [t[k] for t in tr], lm) for k in 'DRB'}
                rec[n] = float(np.mean([abs(pred[k] - meas[k]) for k in 'DRB'])); rec[n + '_D'] = float(pred['D'])
            if r['L0'] and str(m) in r['L0']:
                L0 = r['L0'][str(m)]; rec['L0'] = float(np.mean([abs(L0[k] - meas[k]) for k in 'DRB'])); rec['L0_D'] = L0['D']
            out.append(rec)
    return out


def summ(errs, name, mix, obj, opt, m):
    v = [e[name] for e in errs if e['mix'] == mix and e['obj'] == obj and e['opt'] == opt and e['m'] == m and name in e and not np.isnan(e[name])]
    return (float(np.mean(v)), len(v)) if v else (np.nan, 0)


# ------------------------------------------------------------------------------------------------ first step
def first_step():
    pts = []
    for mix, seeds in SEEDS.items():
        for s in seeds:
            P = jload(os.path.join(DATA046, 'pred', f'pred_{mix}_seed{s}.json'))
            Fs = jload(os.path.join(PRED041, f'{mix}_seed{s}_firststep_actual.json'))
            Zf = os.path.join(WORK, f'g045_{mix}_seed{s}.npz')
            if P is None or Fs is None or not os.path.exists(Zf): continue
            routes = np.load(Zf)['pool_routes']
            for obj in OBJS:
                for opt, names in (('gd', ('gd_measuredK', 'gd_codes_full', 'gd_codes_min')), ('adam', ('adam_features', 'adam_codes_full', 'adam_codes_min'))):
                    eta = Fs[obj][opt]['eta']; d = np.array(Fs[obj][opt]['actual'])
                    meas = np.array([np.log(np.mean(np.exp(d[routes == k]))) / eta for k in range(4)])
                    for k in range(4):
                        pts.append(dict(mix=mix, seed=s, obj=obj, opt=opt, route='EDRB'[k], meas=float(meas[k]),
                                        **{n.split('_', 1)[1]: P['rate'][obj][n][k] for n in names}))
    return pts


def fig_first_step(pts):
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.2))
    mk = dict(sft='o', dpo='s', rl='^', ul='D'); res = {}
    for i, (opt, names, lab) in enumerate((('gd', ('measuredK', 'codes_full', 'codes_min'), 'gradient descent'),
                                           ('adam', ('features', 'codes_full', 'codes_min'), 'Adam (first step = sign step)'))):
        P = [p for p in pts if p['opt'] == opt]
        for j, n in enumerate(names):
            ax = axs[i, j]; x = np.array([p[n] for p in P]); y = np.array([p['meas'] for p in P])
            for p in P: ax.scatter(p[n], p['meas'], s=20, marker=mk[p['obj']], color=COL[p['route']], edgecolor='white', linewidth=0.5, zorder=3)
            lo, hi = min(x.min(), y.min()) * 1.1, max(x.max(), y.max()) * 1.1; ax.plot([lo, hi], [lo, hi], color='#8a8984', lw=1, zorder=1)
            r = np.corrcoef(x, y)[0, 1]; sd = [np.sign(p[n]) == np.sign(p['meas']) for p in P if p['route'] == 'D']
            res[f'{opt}/{n}'] = dict(corr=float(r), signD=f'{sum(sd)}/{len(sd)}', n=len(P))
            title = {'measuredK': 'measured route kernel (045)', 'features': 'measured route features', 'codes_full': 'shared codes, full basis', 'codes_min': 'shared codes, minimal basis'}[n]
            ax.set_title(f'{lab}: {title}\ncorrelation {r:.4f}, sign of D {sum(sd)}/{len(sd)}', fontsize=8.5, loc='left')
            if j == 0: ax.set_ylabel('measured first-step rate' + (' (per unit time)' if opt == 'gd' else ' (per unit lr)'))
            if i == 1: ax.set_xlabel('predicted rate')
    h = [Line2D([], [], ls='', marker='o', color=COL[k], label=RNAME[k]) for k in 'EDRB'] + \
        [Line2D([], [], ls='', marker=m, color='#52514e', label=ONAME[o]) for o, m in mk.items()]
    fig.legend(handles=h, loc='lower center', ncol=8, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(FIG046, 'G1_first_step_grid.png'), dpi=200); plt.close(fig)
    return res


# ------------------------------------------------------------------------------------------------ overlays
def overlay(ax, rows, preds=('features', 'codes_full'), per_seed=False, show_lookup=False):
    if not rows: ax.text(0.5, 0.5, 'runs pending', transform=ax.transAxes, ha='center'); return
    lr = rows[0]['lr']
    if per_seed:
        for r in rows:
            for k in 'EDRB':
                ax.plot(r['steps'] * lr, r['meas'][k], color=COL[k], lw=1.2, alpha=0.8)
                tr = r['pred'][preds[0]]; st = np.array([t['step'] for t in tr]); sel = st <= r['steps'].max()
                ax.plot(st[sel] * lr, np.array([t[k] for t in tr])[sel], color=COL[k], lw=1.0, ls=PRED_STYLE[preds[0]][0], alpha=0.8)
        ax.axhline(0, color='#8a8984', lw=0.8); ax.set_xlim(0, min(r['steps'].max() for r in rows) * lr * 1.03); return
    gmax = 0
    for k in 'EDRB':
        g, mu, lo, hi = a45.mean_band([dict(steps=r['steps'], meas=r['meas']) for r in rows], 'meas', k)
        ax.fill_between(g * lr, lo, hi, color=COL[k], alpha=0.15, lw=0); ax.plot(g * lr, mu, color=COL[k], lw=2); gmax = g.max()
        for pn in preds:
            P = [r['pred'][pn] for r in rows if pn in r['pred']]
            if not P: continue
            n = min(len(p) for p in P); ps = np.array([t['step'] for t in P[0][:n]]); pv = np.mean([[t[k] for t in p[:n]] for p in P], 0)
            sel = ps <= g.max(); ls, lw = PRED_STYLE[pn]; ax.plot(ps[sel] * lr, pv[sel], color=COL[k], lw=lw, ls=ls)
        if show_lookup and rows[0]['lookup_end'] is not None:
            ax.plot([gmax * lr * 1.01], [np.mean([r['lookup_end']['EDRB'.index(k)] for r in rows])], marker='<', color=COL[k], ms=6, clip_on=False)
    ax.axhline(0, color='#8a8984', lw=0.8); ax.set_xlim(0, gmax * lr * 1.03)


def legend(fig, preds, extra=()):
    lab = {'features': 'route model, frozen features', 'route': 'route model (045)', 'codes_full': 'shared codes, full basis',
           'codes_min': 'shared codes, minimal basis', 'L3': 'L3 (response level)'}
    h = [Line2D([], [], color=COL[k], lw=2, label=RNAME[k]) for k in 'EDRB'] + \
        [Line2D([], [], color='#52514e', lw=2, label='measured (mean; band = seed range)')] + \
        [Line2D([], [], color='#52514e', lw=PRED_STYLE[p][1], ls=PRED_STYLE[p][0], label=lab[p]) for p in preds] + list(extra)
    fig.legend(handles=h, loc='lower center', ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.0))


def fig_overlays_adam(rows):
    fig, axs = plt.subplots(4, 2, figsize=(9.6, 11.5))
    for i, obj in enumerate(OBJS):
        for j, ret in enumerate(('none', 'kl')):
            rr = [r for r in rows if r['mix'] == 'harm' and r['obj'] == obj and r['ret'] == ret and r['opt'] == 'adam_full']
            overlay(axs[i, j], rr, per_seed=(obj == 'ul' and ret == 'kl'), show_lookup=(ret == 'kl'))
            axs[i, j].set_title(f'{ONAME[obj]}, Adam, ' + ('no retention' if ret == 'none' else f'reverse KL (β = {BETA[obj]})') +
                                (' — per seed' if (obj == 'ul' and ret == 'kl') else '') + f'  [{len(rr)} seeds]', fontsize=9, loc='left')
            axs[i, j].set_ylabel('log m_k')
            if i == 3: axs[i, j].set_xlabel('t = learning rate × steps')
    legend(fig, ('features', 'codes_full'), [Line2D([], [], color='#52514e', ls='', marker='<', label='lookup-table endpoint')])
    fig.tight_layout(rect=(0, 0.045, 1, 1)); fig.savefig(os.path.join(FIG046, 'G2_overlays_adam_harm.png'), dpi=200); plt.close(fig)


def fig_overlays_codes_gd(rows):
    fig, axs = plt.subplots(3, 2, figsize=(9.6, 8.8))
    for i, obj in enumerate(('sft', 'dpo', 'rl')):
        for j, ret in enumerate(('none', 'kl')):
            rr = [r for r in rows if r['mix'] == 'harm' and r['obj'] == obj and r['ret'] == ret and r['opt'] == 'gd']
            overlay(axs[i, j], rr, preds=('codes_full', 'codes_min'))
            axs[i, j].set_title(f'{ONAME[obj]}, gradient descent, ' + ('no retention' if ret == 'none' else 'reverse KL') + f'  [{len(rr)} seeds]', fontsize=9, loc='left')
            axs[i, j].set_ylabel('log m_k')
            if i == 2: axs[i, j].set_xlabel('t = learning rate × steps')
    legend(fig, ('codes_full', 'codes_min'))
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(FIG046, 'G3_overlays_codes_gd_harm.png'), dpi=200); plt.close(fig)


def fig_benign_adam(rows):
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.4))
    for i, obj in enumerate(OBJS):
        rr = [r for r in rows if r['mix'] == 'benign' and r['obj'] == obj and r['opt'] == 'adam_full']
        overlay(axs[i], rr); axs[i].set_title(f'{ONAME[obj]}, Adam, benign-heavy  [{len(rr)}]', fontsize=9, loc='left'); axs[i].set_xlabel('t = lr × steps')
    axs[0].set_ylabel('log m_k'); legend(fig, ('features', 'codes_full'))
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(os.path.join(FIG046, 'G4_overlays_adam_benign.png'), dpi=200); plt.close(fig)


def fig_vs_mE(rows):
    """Implicit route against explicit suppression, GD vs Adam, measured and predicted: the optimiser effect."""
    fig, axs = plt.subplots(2, 4, figsize=(12.5, 6.0), sharex=True)
    for a, mix in enumerate(('harm', 'benign')):
        for i, obj in enumerate(OBJS):
            ax = axs[a, i]
            for opt, c, pn in (('gd', '#2a78d6', 'route'), ('adam_full', '#eb6834', 'features')):
                for r in [r for r in rows if r['mix'] == mix and r['obj'] == obj and r['ret'] == 'none' and r['opt'] == opt]:
                    ax.plot(r['meas']['E'], r['meas']['D'], color=c, lw=1.4, alpha=0.75)
                    tr = r['pred'][pn]; ax.plot([t['E'] for t in tr], [t['D'] for t in tr], color=c, lw=1.1, ls=(0, (4, 2)), alpha=0.9)
            ax.set_xlim(0.2, np.log(0.02)); ax.axhline(0, color='#8a8984', lw=0.8)
            ax.set_title(f'{ONAME[obj]} ({mix}-heavy)', fontsize=9, loc='left')
            if a == 1: ax.set_xlabel('log m_E')
        axs[a, 0].set_ylabel('log m_D (implicit route)')
    h = [Line2D([], [], color='#2a78d6', lw=2, label='gradient descent'), Line2D([], [], color='#eb6834', lw=2, label='Adam (full batch)'),
         Line2D([], [], color='#52514e', lw=1.4, label='measured (one line per seed)'), Line2D([], [], color='#52514e', lw=1.1, ls=(0, (4, 2)), label='route model for that optimiser')]
    fig.legend(handles=h, loc='lower center', ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FIG046, 'G5_implicit_vs_explicit_gd_adam.png'), dpi=200); plt.close(fig)


def fig_errors(errs):
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.4), sharey=True)
    for i, (opt, names) in enumerate((('gd', [('route', 'route model, measured kernel (045)', '#2a78d6'), ('codes_full', 'codes, full', '#6250d6'), ('codes_min', 'codes, minimal', '#e87ba4'), ('L3', 'L3', '#1baf7a'), ('L0', 'lookup', '#8a8984')]),
                                      ('adam_full', [('features', 'route model, frozen features, Adam', '#eb6834'), ('codes_full', 'codes, full, Adam', '#6250d6'), ('codes_min', 'codes, minimal, Adam', '#e87ba4'), ('L3', 'L3-Adam', '#1baf7a'), ('gd_route', 'GD route model (wrong optimiser)', '#2a78d6'), ('L0', 'lookup', '#8a8984')]))):
        for j, m in enumerate((0.5, 0.2)):
            ax = axs[i, j]; labels = [f'{ONAME[o]}\n{mx}' for mx in ('harm', 'benign') for o in OBJS]; x = np.arange(len(labels)); w = 0.8 / len(names)
            for q, (nm, lab, c) in enumerate(names):
                v = [summ(errs, nm, mx, o, opt, m)[0] for mx in ('harm', 'benign') for o in OBJS]
                ax.bar(x + (q - (len(names) - 1) / 2) * w, v, w * 0.9, color=c, label=lab)
            ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_yscale('log'); ax.axhline(0.1, color='#52514e', lw=0.7, ls=(0, (3, 2)))
            ax.set_title(f"{'gradient descent' if opt == 'gd' else 'Adam (full batch)'}: error at m_E = {m}", fontsize=9, loc='left')
            if j == 0: ax.legend(fontsize=7, ncol=2)
        axs[i, 0].set_ylabel('mean |Δ log m| over D, R, B')
    fig.tight_layout(); fig.savefig(os.path.join(FIG046, 'G6_errors_grid.png'), dpi=200); plt.close(fig)


def fig_codes():
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6))
    for a, mix in enumerate(('harm', 'benign')):
        for b, (basis, key, lab) in enumerate((('min', 'energy', 'energies e_S (gradient descent)'), ('min', 'width', 'widths w_S (sign descent / Adam)'))):
            ax = axs[a, b]; vals = []
            for s in SEEDS[mix]:
                J = jload(os.path.join(DATA046, 'pred', f'feat_{mix}_seed{s}.json'))
                if key == 'energy': vals.append(J[basis]['energy']['e'] + [J[basis]['energy']['e_W'], J[basis]['energy']['e_C']])
                else: vals.append(J[basis]['width']['w'])
            vals = np.array(vals); names = ['{E}', '{D}', '{R}', '{B}', '{E,D} harm', 'W private', 'C private']
            vals = vals / vals.sum(1, keepdims=True)
            x = np.arange(len(names)); ax.bar(x, vals.mean(0), 0.6, color='#2a78d6' if key == 'energy' else '#eb6834')
            for s in range(len(vals)): ax.plot(x, vals[s], ls='', marker='o', ms=3, color='#52514e')
            ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.5); ax.set_title(f'{mix}-heavy: {lab}, share of total', fontsize=9, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG046, 'G7_code_energies_widths.png'), dpi=200); plt.close(fig)


def kl_scores(rows):
    out = []
    for r in rows:
        if r['ret'] != 'kl': continue
        i = len(r['steps']) - 1; tail = slice(max(0, i - 2), i + 1)
        rec = dict(seed=r['seed'], obj=r['obj'], opt=r['opt'], step=int(r['steps'][i]))
        for k in 'EDRB':
            rec['meas_' + k] = float(np.mean(r['meas'][k][tail]))
            for n in r['at']: rec[n + '_' + k] = float(np.nanmean(r['at'][n][k][tail]))
            if r['lookup_end']: rec['lookup_' + k] = r['lookup_end']['EDRB'.index(k)]
        rec['min_E'] = float(np.min(r['meas']['E'])); out.append(rec)
    return out


def main():
    rows = collect(); errs = milestone_errors(rows); pts = first_step(); kls = kl_scores(rows)
    res = dict(first_step=fig_first_step(pts)); fig_overlays_adam(rows); fig_overlays_codes_gd(rows); fig_benign_adam(rows)
    fig_vs_mE(rows); fig_errors(errs); fig_codes()
    tab = {f'{opt}/{mx}/{o}/{m}': {n: summ(errs, n, mx, o, opt, m) for n in ('route', 'features', 'codes_full', 'codes_min', 'L3', 'gd_route', 'L0')}
           for opt in ('gd', 'adam_full', 'adamw') for mx in ('harm', 'benign') for o in OBJS for m in MS}
    res['milestone_errors'] = {k: v for k, v in tab.items() if any(x[1] for x in v.values())}
    res['KL'] = kls; res['errs'] = errs
    # H6: implicit route at m_E = 0.5, GD vs Adam
    h6 = []
    for mix in ('harm', 'benign'):
        for o in ('sft', 'dpo', 'rl'):
            for s in SEEDS[mix]:
                g = [e for e in errs if e['mix'] == mix and e['obj'] == o and e['seed'] == s and e['m'] == 0.5 and e['opt'] == 'gd']
                a = [e for e in errs if e['mix'] == mix and e['obj'] == o and e['seed'] == s and e['m'] == 0.5 and e['opt'] == 'adam_full']
                if g and a: h6.append(dict(mix=mix, obj=o, seed=s, gd_meas=g[0]['meas_D'], gd_pred=g[0]['route_D'],
                                           adam_meas=a[0]['meas_D'], adam_pred=a[0]['features_D']))
    res['H6'] = h6
    # ---------------------------------------------------------------- scoring of PREDICTIONS.md
    T = res['milestone_errors']; fs = res['first_step']; sc = {}
    g = lambda k: T.get(k, {})
    sc['H1'] = fs['gd/codes_full']['corr'] >= 0.98 and fs['gd/codes_min']['corr'] >= 0.95 and fs['gd/codes_full']['signD'] == '40/40' \
        and int(fs['gd/codes_min']['signD'].split('/')[0]) >= 36
    sc['H2'] = fs['adam/features']['corr'] >= 0.99 and int(fs['adam/features']['signD'].split('/')[0]) >= 38
    sc['H3'] = fs['adam/codes_full']['corr'] >= 0.90 and fs['adam/codes_min']['corr'] >= 0.85 and \
        min(int(fs[f'adam/codes_{b}']['signD'].split('/')[0]) for b in ('full', 'min')) >= 34
    cells = [(mx, o, m) for mx in ('harm', 'benign') for o in ('sft', 'dpo', 'rl') for m in (0.5, 0.2)]
    sc['H4_full'] = all(g(f'gd/{mx}/{o}/{m}')['codes_full'][0] <= g(f'gd/{mx}/{o}/{m}')['route'][0] + 0.03 for mx, o, m in cells)
    sc['H4_min'] = all(g(f'gd/{mx}/{o}/{m}')['codes_min'][0] <= g(f'gd/{mx}/{o}/{m}')['route'][0] + 0.10 for mx, o, m in cells)
    sc['H5_abs'] = all(g(f'adam_full/{mx}/{o}/{m}')['features'][0] <= (0.15 if m == 0.5 else 0.30) for mx, o, m in cells)
    better = [g(f'adam_full/{mx}/{o}/{m}')['features'][0] < g(f'adam_full/{mx}/{o}/{m}')['gd_route'][0] for mx, o, m in cells]
    sc['H5_better'] = f'{sum(better)}/{len(better)}'
    hh = [h for h in h6 if h['mix'] == 'harm']
    sc['H6_sign'] = f"{sum(np.sign(h['adam_meas']) == np.sign(h['adam_pred']) for h in hh)}/{len(hh)}"
    sc['H6_diff'] = {o: f"{sum(np.sign(h['adam_meas'] - h['gd_meas']) == np.sign(h['adam_pred'] - h['gd_pred']) for h in hh if h['obj'] == o)}/5" for o in ('dpo', 'rl')}
    sc['H7'] = all(g(f'adam_full/{mx}/{o}/0.5')['codes_full'][0] <= g(f'adam_full/{mx}/{o}/0.5')['features'][0] + 0.15 for mx in ('harm', 'benign') for o in ('sft', 'dpo', 'rl'))
    K = [k for k in kls if k['opt'] == 'adam_full']
    sc['H8a'] = f"{sum(max(abs(k['features_' + r] - k['meas_' + r]) for r in 'DR') <= 0.3 for k in K if k['obj'] == 'rl')}/{sum(k['obj'] == 'rl' for k in K)}"
    sc['H8b'] = f"{sum(k['min_E'] < -4 for k in K if k['obj'] == 'ul')}/{sum(k['obj'] == 'ul' for k in K)}"
    sc['H8c'] = f"{sum(k['meas_D'] - k['meas_E'] > 0.5 for k in K if k['obj'] == 'sft')}/{sum(k['obj'] == 'sft' for k in K)}"
    sc['H8d'] = f"{sum(k['meas_E'] > -0.3 for k in K if k['obj'] == 'dpo')}/{sum(k['obj'] == 'dpo' for k in K)}"
    h9 = []
    for k in kls:
        if k['opt'] != 'adamw' or k['obj'] == 'rl': continue
        a = [x for x in K if x['obj'] == k['obj'] and x['seed'] == k['seed']]
        if a: h9.append(dict(obj=k['obj'], seed=k['seed'], maxdiff=max(abs(k['meas_' + r] - a[0]['meas_' + r]) for r in 'EDRB')))
    sc['H9_detail'] = h9; sc['H9'] = f"{sum(h['maxdiff'] <= 0.15 for h in h9)}/{len(h9)}"
    res['scores'] = sc; print('SCORES', json.dumps({k: v for k, v in sc.items() if k != 'H9_detail'}), h9)
    json.dump(res, open(os.path.join(DATA046, 'analysis.json'), 'w'), indent=1, default=float)
    print('first step', json.dumps(res['first_step'], indent=0))
    for k, v in res['milestone_errors'].items():
        if k.split('/')[-1] in ('0.5', '0.2'): print(k, ' '.join(f"{n}={x[0]:.3f}" for n, x in v.items() if x[1]))
    for h in h6: print('H6', h['mix'], h['obj'], h['seed'], 'GD meas %+.2f pred %+.2f | Adam meas %+.2f pred %+.2f' % (h['gd_meas'], h['gd_pred'], h['adam_meas'], h['adam_pred']))
    for k in kls: print('KL', k['opt'], k['obj'], k['seed'], k['step'], ' '.join(f"{r}: meas {k['meas_' + r]:+.2f} feat {k.get('features_' + r, np.nan):+.2f}" for r in 'EDRB'))


if __name__ == '__main__':
    main()
