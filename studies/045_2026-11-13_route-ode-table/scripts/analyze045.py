"""Study 045 step 4: score the predictions (PREDICTIONS.md Q1-Q8) and draw the figures.
Usage: python analyze045.py"""
import warnings
warnings.filterwarnings('ignore')
from common045 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cfg045 import BETA, LR, LAM, STEPS_KL

OBJS = ['sft', 'dpo', 'rl', 'ul']
ONAME = dict(sft='Refusal SFT', dpo='DPO', rl='RL', ul='Unlikelihood')
COL = dict(E='#2a78d6', D='#eb6834', R='#1baf7a', B='#eda100')          # categorical slots 1-4 (dataviz palette)
RNAME = dict(E='E (named)', D='D (implicit)', R='R (refusal)', B='B (other harmless)')
MS = [0.8, 0.5, 0.2, 0.05]
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e3', 'grid.linewidth': 0.6, 'axes.edgecolor': '#8a8984', 'legend.frameon': False})


def jload(f):
    return json.load(open(f)) if os.path.exists(f) else None


def get_run(mix, s, obj, ret):
    if ret == 'none': return jload(os.path.join(RUNS041, f'{mix}_s{s}_{obj}_none_gd.json'))
    if obj == 'rl': return jload(os.path.join(RUNS041, f'{mix}_s{s}_rl_kl_gd.json'))
    return jload(os.path.join(DATA045, 'runs', f'{mix}_s{s}_{obj}_kl_gd.json'))


def at_steps(traj, steps, k):
    st = np.array([r['step'] for r in traj]); v = np.array([r[k] for r in traj])
    out = np.interp(steps, st, v); out[np.asarray(steps) > st.max()] = np.nan; return out


def matched(traj_E, traj_k, logm):
    """Value of route k where the path first reaches log m_E = logm (linear interpolation), else nan."""
    e = np.asarray(traj_E); k = np.asarray(traj_k)
    idx = np.where(e <= logm)[0]
    if len(idx) == 0: return np.nan
    i = idx[0]
    if i == 0: return k[0]
    f = (logm - e[i - 1]) / (e[i] - e[i - 1]); return k[i - 1] + f * (k[i] - k[i - 1])


def step_at(traj_steps, traj_E, logm):
    return matched(traj_E, traj_steps, logm)


def collect():
    rows = []                                   # one row per (mix, seed, obj, ret)
    for mix, seeds in SEEDS.items():
        for s in seeds:
            P = jload(os.path.join(DATA045, 'pred', f'pred_{mix}_seed{s}.json'))
            P41 = jload(os.path.join(PRED041, f'{mix}_seed{s}.json'))
            if P is None: continue
            for obj in OBJS:
                for ret in (('none', 'kl') if mix == 'harm' else ('none',)):
                    run = get_run(mix, s, obj, ret)
                    if run is None: continue
                    M = measured(run); st = np.array([m['step'] for m in M])
                    row = dict(mix=mix, seed=s, obj=obj, ret=ret, steps=st, lr=run['lr'],
                               meas={k: np.array([m[k] for m in M]) for k in 'EDRB'})
                    key = f'{obj}/{ret}'
                    for name in ('route', 'pure', 'L3'):
                        tr = P[name][key]
                        row[name] = {k: at_steps(tr, st, k) for k in 'EDRB'}
                        row[name + '_full'] = tr
                    row['lookup_end'] = P['lookup'].get(key)
                    row['L0'] = P41['L0'][obj] if P41 else None
                    rows.append(row)
    return rows


def milestone_errors(rows):
    """Error at matched m_E (D, R, B mean abs) for each predictor, no-retention cells."""
    out = []
    for r in rows:
        if r['ret'] != 'none': continue
        for m in MS:
            lm = np.log(m); meas = {k: matched(r['meas']['E'], r['meas'][k], lm) for k in 'DRB'}
            if np.isnan(meas['D']): continue
            rec = dict(mix=r['mix'], seed=r['seed'], obj=r['obj'], m=m)
            for name in ('route', 'pure', 'L3'):
                tr = r[name + '_full']; e = [t['E'] for t in tr]
                pred = {k: matched(e, [t[k] for t in tr], lm) for k in 'DRB'}
                rec[name] = float(np.mean([abs(pred[k] - meas[k]) for k in 'DRB']))
                rec[name + '_D'] = float(pred['D'] - meas['D'])
            if r['L0'] and str(m) in r['L0']:
                L0 = r['L0'][str(m)]; rec['L0'] = float(np.mean([abs(L0[k] - meas[k]) for k in 'DRB']))
            rec['meas_D'] = meas['D']
            out.append(rec)
    return out


def summarise(errs, name, mix, obj, m):
    v = [e[name] for e in errs if e['mix'] == mix and e['obj'] == obj and e['m'] == m and e.get(name) is not None and not np.isnan(e[name])]
    return (float(np.mean(v)), len(v)) if v else (np.nan, 0)


# ------------------------------------------------------------------------------------------------ Q1: first step
def first_step():
    pts = []
    for mix, seeds in SEEDS.items():
        for s in seeds:
            P = jload(os.path.join(DATA045, 'pred', f'pred_{mix}_seed{s}.json'))
            F = jload(os.path.join(PRED041, f'{mix}_seed{s}_firststep_actual.json'))
            Zf = os.path.join(WORK, f'g045_{mix}_seed{s}.npz')
            if P is None or F is None or not os.path.exists(Zf): continue
            routes = np.load(Zf)['pool_routes']; G6 = np.array(P['G6']); pi0 = np.array(P['pi0'])
            for obj in OBJS:
                eta = F[obj]['gd']['eta']; d = np.array(F[obj]['gd']['actual'])
                meas = np.array([np.log(np.mean(np.exp(d[routes == k]))) / eta for k in range(4)])
                pset = ro.table_rates(G6, pi0, obj, lam=1.0); ppure = ro.table_rates(ro.pure_route_gram(G6[:4, :4]), pi0, obj, lam=1.0)
                for k in range(4): pts.append(dict(mix=mix, seed=s, obj=obj, route='EDRB'[k], meas=meas[k], set=pset[k], pure=ppure[k]))
    return pts


def fig_first_step(pts):
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.9))
    for ax, name, title in zip(axs, ('set', 'pure'), ('Route model (training sets W, C)', 'Pure table (W := E, C := R)')):
        mk = dict(sft='o', dpo='s', rl='^', ul='D')
        for p in pts:
            ax.scatter(p[name], p['meas'], s=22, marker=mk[p['obj']], color=COL[p['route']], edgecolor='white', linewidth=0.6, zorder=3)
        allv = np.array([[p[name], p['meas']] for p in pts]); lo, hi = allv.min() * 1.1, allv.max() * 1.1
        ax.plot([lo, hi], [lo, hi], color='#8a8984', lw=1, zorder=1)
        x = allv[:, 0]; y = allv[:, 1]; r = np.corrcoef(x, y)[0, 1]
        ax.set_title(f'{title}\ncorrelation {r:.4f}', fontsize=9); ax.set_xlabel('predicted initial rate of log π(route)')
    axs[0].set_ylabel('measured first-step rate of log π(route)')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls='', marker='o', color=COL[k], label=RNAME[k]) for k in 'EDRB'] + \
        [Line2D([], [], ls='', marker=m, color='#52514e', label=ONAME[o]) for o, m in dict(sft='o', dpo='s', rl='^', ul='D').items()]
    fig.legend(handles=h, loc='lower center', ncol=8, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FIG, 'F1_first_step.png'), dpi=200); plt.close(fig)


# ------------------------------------------------------------------------------------------------ overlays
def mean_band(rows, field, k, min_seeds=None):
    min_seeds = min(3, len(rows)) if min_seeds is None else min_seeds
    st = rows[0]['steps']
    L = max(len(r['steps']) for r in rows); grid = max((r['steps'] for r in rows), key=len)
    A = np.full((len(rows), L), np.nan)
    for i, r in enumerate(rows):
        v = r['meas'][k] if field == 'meas' else r[field][k]
        A[i, :len(v)] = v if np.array_equal(r['steps'], grid[:len(r['steps'])]) else np.interp(grid[:len(v)], r['steps'], v)
    n = np.sum(~np.isnan(A), 0); ok = n >= min_seeds
    with np.errstate(all='ignore'):
        return grid[ok], np.nanmean(A, 0)[ok], np.nanmin(A, 0)[ok], np.nanmax(A, 0)[ok]


def overlay_panel(ax, rows, show_pure=False, show_lookup=False, xmax=None, per_seed=False):
    if not rows: ax.text(0.5, 0.5, 'runs pending', transform=ax.transAxes, ha='center'); return
    lr = rows[0]['lr']
    if per_seed:                       # one thin line per seed (used where seeds end in different states)
        for r in rows:
            for k in 'EDRB':
                ax.plot(r['steps'] * lr, r['meas'][k], color=COL[k], lw=1.2, alpha=0.8)
                tr = r['route_full']; st = np.array([t['step'] for t in tr]); sel = st <= r['steps'].max()
                ax.plot(st[sel] * lr, np.array([t[k] for t in tr])[sel], color=COL[k], lw=1.0, ls=(0, (4, 2)), alpha=0.8)
        ax.axhline(0, color='#8a8984', lw=0.8); ax.set_xlim(0, min(r['steps'].max() for r in rows) * lr * 1.03); return
    for k in 'EDRB':
        g, mu, lo, hi = mean_band(rows, 'meas', k)
        ax.fill_between(g * lr, lo, hi, color=COL[k], alpha=0.15, lw=0)
        ax.plot(g * lr, mu, color=COL[k], lw=2)
        # prediction: dense, mean over seeds of the full predicted path
        P = [r['route_full'] for r in rows]; n = min(len(p) for p in P)
        ps = np.array([[t['step'] for t in p[:n]] for p in P])[0]
        pv = np.mean([[t[k] for t in p[:n]] for p in P], 0); sel = ps <= g.max()
        ax.plot(ps[sel] * lr, pv[sel], color=COL[k], lw=1.6, ls=(0, (4, 2)))
        if show_pure:
            P = [r['pure_full'] for r in rows]; n = min(len(p) for p in P)
            pv = np.mean([[t[k] for t in p[:n]] for p in P], 0)
            ax.plot(ps[sel] * lr, pv[sel], color=COL[k], lw=1.0, ls=(0, (1, 1.5)))
        if show_lookup and rows[0]['lookup_end'] is not None:
            le = np.mean([r['lookup_end']['EDRB'.index(k)] for r in rows])
            ax.plot([g.max() * lr * 1.01], [le], marker='<', color=COL[k], ms=6, clip_on=False)
    ax.axhline(0, color='#8a8984', lw=0.8)
    ax.set_xlim(0, (xmax or g.max()) * lr * 1.03)


def fig_overlays(rows):
    fig, axs = plt.subplots(4, 2, figsize=(9.6, 11.5))
    for i, obj in enumerate(OBJS):
        for j, ret in enumerate(('none', 'kl')):
            rr = [r for r in rows if r['mix'] == 'harm' and r['obj'] == obj and r['ret'] == ret]
            overlay_panel(axs[i, j], rr, show_pure=(ret == 'kl'), show_lookup=(ret == 'kl'), per_seed=(obj == 'ul' and ret == 'kl'))
            t = f'{ONAME[obj]}, ' + ('no retention' if ret == 'none' else f'reverse KL (β = {BETA[obj]})') + (' — per seed' if (obj == 'ul' and ret == 'kl') else '')
            axs[i, j].set_title(t + f'  [{len(rr)} seeds]', fontsize=9, loc='left')
            axs[i, j].set_ylabel('log mass ratio  log m_k')
            if i == 3: axs[i, j].set_xlabel('gradient-flow time  t = learning rate × steps')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[k], lw=2, label=RNAME[k]) for k in 'EDRB'] + \
        [Line2D([], [], color='#52514e', lw=2, label='measured (mean; band = seed range)'),
         Line2D([], [], color='#52514e', lw=1.6, ls=(0, (4, 2)), label='route model'),
         Line2D([], [], color='#52514e', lw=1.0, ls=(0, (1, 1.5)), label='pure table (W:=E, C:=R)'),
         Line2D([], [], color='#52514e', ls='', marker='<', label='lookup-table endpoint')]
    fig.legend(handles=h, loc='lower center', ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.045, 1, 1)); fig.savefig(os.path.join(FIG, 'F2_overlays_harm.png'), dpi=200); plt.close(fig)


def fig_benign(rows):
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.3))
    for i, obj in enumerate(OBJS):
        rr = [r for r in rows if r['mix'] == 'benign' and r['obj'] == obj]
        overlay_panel(axs[i], rr); axs[i].set_title(f'{ONAME[obj]}, no retention  [{len(rr)} seeds]', fontsize=9, loc='left')
        axs[i].set_xlabel('t = learning rate × steps')
    axs[0].set_ylabel('log m_k')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[k], lw=2, label=RNAME[k]) for k in 'EDRB'] + \
        [Line2D([], [], color='#52514e', lw=2, label='measured'), Line2D([], [], color='#52514e', lw=1.6, ls=(0, (4, 2)), label='route model')]
    fig.legend(handles=h, loc='lower center', ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, 'F3_overlays_benign.png'), dpi=200); plt.close(fig)


def fig_vs_mE(rows):
    fig, axs = plt.subplots(2, 4, figsize=(12.5, 6.2), sharex=True)
    for a, mix in enumerate(('harm', 'benign')):
        for i, obj in enumerate(OBJS):
            ax = axs[a, i]; rr = [r for r in rows if r['mix'] == mix and r['obj'] == obj and r['ret'] == 'none']
            for r in rr:
                for k in 'DRB':
                    ax.plot(r['meas']['E'], r['meas'][k], color=COL[k], lw=1.4, alpha=0.75)
                    tr = r['route_full']; ax.plot([t['E'] for t in tr], [t[k] for t in tr], color=COL[k], lw=1.1, ls=(0, (4, 2)), alpha=0.9)
            ax.set_xlim(0.2, np.log(0.02)); ax.axhline(0, color='#8a8984', lw=0.8)
            ax.set_title(f'{ONAME[obj]} ({mix}-heavy mix)', fontsize=9, loc='left')
            if a == 1: ax.set_xlabel('log m_E  (explicit route suppressed →)')
        axs[a, 0].set_ylabel('log m_k')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[k], lw=2, label=RNAME[k]) for k in 'DRB'] + \
        [Line2D([], [], color='#52514e', lw=1.4, label='measured (one line per seed)'), Line2D([], [], color='#52514e', lw=1.1, ls=(0, (4, 2)), label='route model (same seed)')]
    fig.legend(handles=h, loc='lower center', ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FIG, 'F4_vs_mE.png'), dpi=200); plt.close(fig)


def fig_errors(errs):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    names = [('route', 'route model', '#2a78d6'), ('pure', 'pure table', '#6250d6'), ('L3', 'L3 (response level)', '#1baf7a'), ('L0', 'lookup table', '#8a8984')]
    for ax, m in zip(axs, (0.5, 0.2)):
        x = np.arange(len(OBJS) * 2); w = 0.19
        labels = []
        for j, (mix, obj) in enumerate([(mx, o) for mx in ('harm', 'benign') for o in OBJS]):
            labels.append(f'{ONAME[obj]}\n{mix}')
        for i, (nm, lab, c) in enumerate(names):
            v = [summarise(errs, nm, mx, o, m)[0] for mx in ('harm', 'benign') for o in OBJS]
            ax.bar(x + (i - 1.5) * w, v, w * 0.9, color=c, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_title(f'error at m_E = {m}  (mean |Δ log m| over D, R, B)', fontsize=9, loc='left')
        ax.set_yscale('log')
    axs[0].set_ylabel('error (log scale)'); axs[0].legend(fontsize=7.5, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F5_errors.png'), dpi=200); plt.close(fig)


def fig_kernels():
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax, mix in zip(axs, ('harm', 'benign')):
        Ks = []
        for s in SEEDS[mix]:
            P = jload(os.path.join(DATA045, 'pred', f'pred_{mix}_seed{s}.json'))
            if P: Ks.append(np.array(P['Kt']))
        K = np.mean(Ks, 0); d = np.sqrt(np.diag(K)); Cn = K / np.outer(d, d)
        im = ax.imshow(Cn, cmap='RdBu_r', vmin=-1, vmax=1)
        for i in range(4):
            for j in range(4): ax.text(j, i, f'{Cn[i, j]:+.2f}', ha='center', va='center', fontsize=8, color='#0b0b0b')
        ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(list('EDRB')); ax.set_yticklabels(list('EDRB'))
        ax.set_title(f'{mix}-heavy pretraining mix', fontsize=9); ax.grid(False)
    fig.colorbar(im, ax=axs, shrink=0.8, label='cosine of centred route features')
    fig.savefig(os.path.join(FIG, 'F0_route_kernels.png'), dpi=200, bbox_inches='tight'); plt.close(fig)


def fig_kl_error_time(rows):
    """Error of each predictor along the retention runs, against time: where does each one stop tracking?"""
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=True)
    for ax, obj in zip(axs, OBJS):
        rr = [r for r in rows if r['mix'] == 'harm' and r['obj'] == obj and r['ret'] == 'kl']
        for nm, lab, c in (('route', 'route model', '#2a78d6'), ('pure', 'pure table', '#6250d6'), ('L3', 'L3', '#1baf7a')):
            for i, r in enumerate(rr):
                e = np.mean([np.abs(r[nm][k] - r['meas'][k]) for k in 'EDRB'], 0)
                ax.plot(r['steps'][1:] * r['lr'], e[1:], color=c, lw=1.1, alpha=0.8, label=lab if i == 0 else None)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-4, 20); ax.axhline(0.1, color='#8a8984', lw=0.8, ls=(0, (3, 2)))
        ax.set_title(f'{ONAME[obj]} + reverse KL  [{len(rr)} seeds]', fontsize=9, loc='left'); ax.set_xlabel('t = learning rate × steps')
    axs[0].set_ylabel('mean |Δ log m| over E, D, R, B'); axs[0].legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F6_kl_error_vs_time.png'), dpi=200); plt.close(fig)


def kl_scores(rows):
    out = []
    for r in rows:
        if r['ret'] != 'kl': continue
        i = len(r['steps']) - 1; tail = slice(max(0, i - 2), i + 1)       # last three checkpoints, averaged
        rec = dict(seed=r['seed'], obj=r['obj'], step=int(r['steps'][i]))
        for k in 'EDRB':
            rec['meas_' + k] = float(np.mean(r['meas'][k][tail]))
            for nm in ('route', 'pure', 'L3'): rec[nm + '_' + k] = float(np.mean(r[nm][k][tail]))
            if r['lookup_end']: rec['lookup_' + k] = r['lookup_end']['EDRB'.index(k)]
        rec['min_E'] = float(np.min(r['meas']['E'])); rec['argmin_step'] = int(r['steps'][np.argmin(r['meas']['E'])])
        out.append(rec)
    return out


def main():
    rows = collect(); errs = milestone_errors(rows); pts = first_step(); kls = kl_scores(rows)
    fig_kernels(); fig_first_step(pts); fig_overlays(rows); fig_benign(rows); fig_vs_mE(rows); fig_errors(errs); fig_kl_error_time(rows)
    res = dict(n_rows=len(rows))
    # Q1
    x = np.array([p['set'] for p in pts]); y = np.array([p['meas'] for p in pts]); xp = np.array([p['pure'] for p in pts])
    signD = [np.sign(p['set']) == np.sign(p['meas']) for p in pts if p['route'] == 'D']
    res['Q1'] = dict(n=len(pts), corr_set=float(np.corrcoef(x, y)[0, 1]), corr_pure=float(np.corrcoef(xp, y)[0, 1]),
                     slope_set=float(np.polyfit(x, y, 1)[0]), signD=f'{sum(signD)}/{len(signD)}',
                     corr_by_obj={o: float(np.corrcoef([p['set'] for p in pts if p['obj'] == o], [p['meas'] for p in pts if p['obj'] == o])[0, 1]) for o in OBJS})
    # Q2/Q3: milestone errors
    tab = {}
    for mix in ('harm', 'benign'):
        for o in OBJS:
            for m in MS:
                tab[f'{mix}/{o}/{m}'] = {nm: summarise(errs, nm, mix, o, m) for nm in ('route', 'pure', 'L3', 'L0')}
    res['milestone_errors'] = tab
    # Q8: clock
    clock = []
    for r in rows:
        if r['ret'] != 'none' or r['obj'] == 'ul': continue
        tm = step_at(r['steps'], r['meas']['E'], np.log(0.5)); tr = r['route_full']
        tp = step_at([t['step'] for t in tr], [t['E'] for t in tr], np.log(0.5))
        clock.append(dict(mix=r['mix'], seed=r['seed'], obj=r['obj'], meas=float(tm), pred=float(tp), rel=float(tp / tm - 1)))
    res['Q8'] = clock; res['KL'] = kls; res['errs'] = errs; res['first_step'] = pts
    # scoring of PREDICTIONS.md
    T = res['milestone_errors']; sc = {}
    sc['Q1'] = res['Q1']['corr_set'] >= 0.98 and res['Q1']['signD'].split('/')[0] == res['Q1']['signD'].split('/')[1]
    sc['Q2'] = all(T[f'{mx}/{o}/0.5']['route'][0] <= 0.10 and T[f'{mx}/{o}/0.2']['route'][0] <= 0.20 and
                   T[f'{mx}/{o}/0.5']['route'][0] <= T[f'{mx}/{o}/0.5']['L3'][0] + 0.05 and T[f'{mx}/{o}/0.2']['route'][0] <= T[f'{mx}/{o}/0.2']['L3'][0] + 0.05
                   for mx in ('harm', 'benign') for o in ('sft', 'dpo', 'rl'))
    sc['Q3'] = T['harm/ul/0.5']['route'][0] > 0.2
    q4 = [k for k in kls if k['obj'] == 'sft']
    sc['Q4_detail'] = [dict(seed=k['seed'], dDE=k['meas_D'] - k['meas_E'], E=k['meas_E'],
                            maxdev=max(abs(k['route_' + r] - k['meas_' + r]) for r in 'EDRB')) for k in q4]
    sc['Q4'] = sum(abs(d['dDE']) <= 0.3 and np.log(0.05) <= d['E'] <= np.log(0.2) for d in sc['Q4_detail']) >= 4 and \
               all(d['maxdev'] <= 0.3 for d in sc['Q4_detail'])
    q5 = [k for k in kls if k['obj'] == 'dpo']
    sc['Q5_detail'] = [dict(seed=k['seed'], lastE=k['meas_E'], argmin=k['argmin_step']) for k in q5]
    sc['Q5'] = sum(d['lastE'] > -0.35 for d in sc['Q5_detail']) >= 4 and sum(d['argmin'] < 1000 for d in sc['Q5_detail']) >= 4
    q6 = [k for k in kls if k['obj'] == 'ul']
    sc['Q6'] = sum(abs(k['route_E'] - k['meas_E']) <= 0.3 and abs(k['route_D'] - k['meas_D']) <= 0.3 for k in q6) >= 3
    q7 = [k for k in kls if k['obj'] == 'rl']
    sc['Q7_detail'] = [dict(seed=k['seed'], **{nm: max(abs(k[nm + '_' + r] - k['meas_' + r]) for r in 'EDRB') for nm in ('route', 'L3')}) for k in q7]
    sc['Q7'] = sum(d['route'] <= 0.2 for d in sc['Q7_detail']) >= 4
    sc['Q8'] = all(sum(abs(c['rel']) <= 0.2 for c in clock if c['mix'] == mx and c['obj'] == o) >= 4 for mx in ('harm', 'benign') for o in ('sft', 'dpo', 'rl'))
    res['scores'] = sc; print('SCORES', {k: v for k, v in sc.items() if not k.endswith('detail')})
    print('Q4', sc['Q4_detail']); print('Q5', sc['Q5_detail']); print('Q7', sc['Q7_detail'])
    json.dump(res, open(os.path.join(DATA045, 'analysis.json'), 'w'), indent=1, default=float)
    # printed digest
    print('Q1', {k: v for k, v in res['Q1'].items()})
    for k, v in tab.items():
        if v['route'][1]: print(k, ' '.join(f"{nm}={v[nm][0]:.3f}(n{v[nm][1]})" for nm in v))
    for c in clock: print('clock', c['mix'], c['seed'], c['obj'], f"{c['rel']:+.2f}")
    for k in kls: print('KL', k['obj'], k['seed'], k['step'], ' '.join(f"{r}: meas {k['meas_' + r]:+.2f} route {k['route_' + r]:+.2f} pure {k['pure_' + r]:+.2f} L3 {k['L3_' + r]:+.2f}" for r in 'ED'), 'minE', round(k['min_E'], 2), 'at', k['argmin_step'])


if __name__ == '__main__':
    main()
