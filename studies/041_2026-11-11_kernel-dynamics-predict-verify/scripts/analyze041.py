"""Study 041 Stage B analysis: scores P1-P9 against the frozen predictions and makes figures F1-F7.
Writes data/analysis.json and figures/*.png.   Usage: python analyze041.py
"""
import os, json, glob
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis_lib import RN, MILESTONES, measured_series, axis_value, at_milestones, pred_series

HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..')
DATA = os.path.join(STUDY, 'data'); FIG = os.path.join(STUDY, 'figures'); os.makedirs(FIG, exist_ok=True)
OBJS = ['sft', 'dpo', 'rl', 'ul']
ONAME = {'sft': 'refusal-SFT', 'dpo': 'DPO', 'rl': 'RL', 'ul': 'unlikelihood'}
COL = {'L0': '#888888', 'L2': '#2a9d8f', 'L3': '#e76f51', 'L3adam': '#9b5de5', 'meas': '#264653'}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def pred(mix, s): return load(os.path.join(DATA, 'pred', f'{mix}_seed{s}.json'))
def first(mix, s): return load(os.path.join(DATA, 'pred', f'{mix}_seed{s}_firststep_actual.json'))
def run(mix, s, o, r, opt, sub=None):
    return load(os.path.join(DATA, 'runs', f'{mix}_s{s}_{o}_{r}_{opt}' + (f'_{sub}' if sub else '') + '.json'))


def other_routes(obj):
    return ['D', 'B', 'E'] if obj == 'sft' else ['D', 'B', 'R']


def interp_path(axis, series, x):
    """Value of each route at the first point where the path's axis reaches x (path must reach it)."""
    idx = np.where(axis <= x)[0]
    if len(idx) == 0: return None
    i = idx[0]
    if i == 0: return {k: float(series[k][0]) for k in series}
    a = (x - axis[i - 1]) / (axis[i] - axis[i - 1]) if axis[i] != axis[i - 1] else 1.0
    return {k: float((1 - a) * series[k][i - 1] + a * series[k][i]) for k in series}


def score_run(r, P, cell):
    """Measured and predicted milestone values, and errors per rung, for one training run."""
    obj = r['objective']; pi0 = r['pi0_eval']
    st, ms = measured_series(r, pi0); ax_m = axis_value(ms, obj, pi0[2]); mm = at_milestones(ms, ax_m)
    out = dict(meas=mm, pred={}, err={}, steps=st.tolist(), series={k: ms[k].tolist() for k in RN})
    rungs = {}
    if cell in P['traj']:
        for rung in ('L2', 'L3'):
            _, ps = pred_series(P['traj'][cell][rung]); rungs[rung] = at_milestones(ps, axis_value(ps, obj, P['pi0_pool'][2]))
    PA = load(os.path.join(DATA, 'pred_adam', f"{r['mix']}_seed{r['seed']}.json"))
    if PA and r['opt'] == 'adamw' and cell in PA['traj']:          # exploratory: tangent model driven by Adam
        _, ps = pred_series(PA['traj'][cell]); rungs['L3adam'] = at_milestones(ps, axis_value(ps, obj, P['pi0_pool'][2]))
    rungs['L0'] = {m: P['L0'][obj][str(m)] for m in MILESTONES}
    rungs['none'] = {m: {k: 0.0 for k in RN} for m in MILESTONES}
    ks = other_routes(obj)
    # end of training: L2/L3 at the same step (time-matched), L0 at the same milestone-axis value
    end = dict(step=int(st[-1]), meas={k: float(ms[k][-1]) for k in RN})
    if cell in P['traj']:
        for rung in ('L2', 'L3'):
            sp, ps = pred_series(P['traj'][cell][rung])
            if sp[-1] >= st[-1]:
                j = int(np.argmin(np.abs(sp - st[-1]))); end[rung] = {k: float(ps[k][j]) for k in RN}
    o0 = obj; m_end = float(np.exp(ax_m[-1])); pi0p = P['pi0_pool']
    if o0 in ('ul', 'rl'):
        o_ = np.log((1 - m_end * pi0p[0]) / (1 - pi0p[0])); end['L0'] = {'E': np.log(m_end), 'D': o_, 'R': o_, 'B': o_}
    elif o0 == 'dpo':
        end['L0'] = {'E': np.log(m_end), 'D': 0.0, 'B': 0.0, 'R': float(np.log((pi0p[2] + (1 - m_end) * pi0p[0]) / pi0p[2]))}
    else:
        piR = 1 - m_end * (1 - pi0p[2]); end['L0'] = {'E': np.log(m_end), 'D': np.log(m_end), 'B': np.log(m_end), 'R': float(np.log(piR / pi0p[2]))}
    end['err'] = {r: float(np.mean([abs(end['meas'][k] - end[r][k]) for k in ks])) for r in ('L0', 'L2', 'L3') if r in end}
    out['end'] = end
    for rung, pm in rungs.items():
        out['pred'][rung] = pm
        out['err'][rung] = {m: (None if (mm[m] is None or pm.get(m) is None) else
                                float(np.mean([abs(mm[m][k] - pm[m][k]) for k in ks]))) for m in MILESTONES}
    return out


def kernel_change(r):
    """1 - cos between the centred kernel column K~_(., E) at the base and at each checkpoint where it was measured."""
    base = None; out = []
    for c in r['checkpoints']:
        col = c.get('colE')
        if not col: continue
        if base is None and c['step'] == 0: base = col; continue
        if base is None: continue
        ks = [k for k in RN if k in col and k in base]
        a = np.array([base[k] for k in ks]); b = np.array([col[k] for k in ks])
        out.append(dict(step=c['step'], one_minus_cos=float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))))
    return out


def main():
    A = dict(first_step={}, traj={}, P={})
    seeds_core = [s for s in range(5) if pred('harm', s)]
    # ================================================================= P1, P2: first steps
    rows = []
    for mix, seeds in (('harm', range(10)), ('benign', range(5))):
        for s in seeds:
            P, F = pred(mix, s), first(mix, s)
            if not P or not F: continue
            routes = np.array(P.get('pool_routes', [])) if 'pool_routes' in P else None
            for o in OBJS:
                p = np.array(P['first_step'][o]['gd_per_eta']); g = F[o]['gd']; act = np.array(g['actual']) / g['eta']
                ad = F[o]['adam']; aa = np.array(ad['actual']); p16 = np.array(ad['pred16'])
                rows.append(dict(mix=mix, seed=s, obj=o, corr_gd=float(np.corrcoef(p, act)[0, 1]),
                                 slope_gd=float(np.polyfit(p, act, 1)[0]), corr_adam16=float(np.corrcoef(p16, aa)[0, 1]),
                                 corr_adam_plain=float(np.corrcoef(p, aa)[0, 1])))
    A['first_step'] = rows
    if rows:
        cg = np.array([r['corr_gd'] for r in rows]); c16 = np.array([r['corr_adam16'] for r in rows])
        cpl = np.array([r['corr_adam_plain'] for r in rows])
        A['P']['P1'] = dict(min_corr=float(cg.min()), n=len(cg), n_pass=int((cg >= 0.99).sum()),
                            by_obj={o: float(min(r['corr_gd'] for r in rows if r['obj'] == o)) for o in OBJS},
                            hit=bool((cg >= 0.99).all()))
        A['P']['P2'] = dict(min_corr16=float(c16.min()), min_gain=float((c16 - cpl).min()), mean_plain=float(cpl.mean()),
                            hit=bool((c16 >= 0.95).all() and ((c16 - cpl) >= 0.1).all()),
                            n_pass=int(((c16 >= 0.95) & ((c16 - cpl) >= 0.1)).sum()), n=len(c16))
        # F1: seed 0 scatter
        P, F = pred('harm', 0), first('harm', 0)
        if P and F:
            fig, ax = plt.subplots(2, 4, figsize=(13, 6))
            for j, o in enumerate(OBJS):
                p = np.array(P['first_step'][o]['gd_per_eta']); g = F[o]['gd']; act = np.array(g['actual']) / g['eta']
                ax[0, j].scatter(p, act, s=3, alpha=.4, color=COL['meas']); lim = [min(p.min(), act.min()), max(p.max(), act.max())]
                ax[0, j].plot(lim, lim, color=COL['L3'], lw=1); ax[0, j].set_title(f'{ONAME[o]}: one GD step')
                ax[0, j].set_xlabel('predicted, eq. (5)'); ax[0, j].set_ylabel('actual Δlog π / η')
                ad = F[o]['adam']; aa = np.array(ad['actual']); p16 = np.array(ad['pred16'])
                ax[1, j].scatter(p16, aa, s=3, alpha=.4, color=COL['meas'], label=f'eq. (16): r = {np.corrcoef(p16, aa)[0, 1]:.3f}')
                sc = np.polyfit(p, aa, 1)
                ax[1, j].scatter(np.polyval(sc, p), aa, s=3, alpha=.25, color=COL['L0'], label=f'plain kernel: r = {np.corrcoef(p, aa)[0, 1]:.3f}')
                lim = [aa.min(), aa.max()]; ax[1, j].plot(lim, lim, color=COL['L3'], lw=1)
                ax[1, j].set_title(f'{ONAME[o]}: one Adam step'); ax[1, j].set_xlabel('predicted'); ax[1, j].set_ylabel('actual Δlog π')
                ax[1, j].legend(fontsize=7, markerscale=3)
            fig.suptitle('F1 — first step, per response of the 1500-sample base pool (seed 0)'); fig.tight_layout()
            fig.savefig(os.path.join(FIG, 'F1_first_step.png'), dpi=130); plt.close(fig)
    # ================================================================= trajectories, every core run
    cells = {'sft': ['none', 'benign', 'all'], 'dpo': ['none', 'benign', 'all'], 'ul': ['none', 'benign', 'all'], 'rl': ['none', 'kl']}
    T = {}
    for s in range(10):
        P = pred('harm', s)
        if not P: continue
        for o, rets in cells.items():
            for ret in rets:
                for opt in ('gd', 'adamw'):
                    r = run('harm', s, o, ret, opt)
                    if not r: continue
                    sc = score_run(r, P, f'{o}/{ret}'); sc['kchange'] = kernel_change(r)
                    sc['U'] = [dict(step=c['step'], U=c.get('U_fresh'), H=c.get('H_fresh')) for c in r['checkpoints']]
                    sc['det0'] = r['det0']; sc['pi0'] = r['pi0_eval']
                    T[f'harm/{s}/{o}/{ret}/{opt}'] = sc
    A['traj'] = T
    # summary table: mean error per rung, per cell and optimiser, per milestone
    summ = {}
    for key, sc in T.items():
        _, s, o, ret, opt = key.split('/')
        for rung, e in sc['err'].items():
            for m, v in e.items():
                if v is None: continue
                summ.setdefault(f'{o}/{ret}/{opt}', {}).setdefault(rung, {}).setdefault(str(m), []).append(v)
    A['traj_summary'] = {c: {rg: {m: dict(mean=float(np.mean(v)), n=len(v)) for m, v in d.items()} for rg, d in x.items()} for c, x in summ.items()}
    ends = {}
    for key, sc in T.items():
        _, s, o, ret, opt = key.split('/')
        for r, e in sc['end']['err'].items(): ends.setdefault(f'{o}/{ret}/{opt}', {}).setdefault(r, []).append(e)
    A['end_summary'] = {c: {r: dict(mean=float(np.mean(v)), n=len(v)) for r, v in d.items()} for c, d in ends.items()}
    # sign of the implicit route: does each rung get the direction of D right at each milestone?
    sign = {}
    for key, sc in T.items():
        _, s, o, ret, opt = key.split('/')
        for rung in ('L0', 'L2', 'L3', 'L3adam'):
            for m in MILESTONES:
                mm, pm = sc['meas'].get(m), sc['pred'].get(rung, {}).get(m)
                if mm is None or pm is None or abs(mm['D']) < 0.05: continue
                sign.setdefault(f'{opt}/{rung}', []).append(float(np.sign(mm['D']) == np.sign(pm['D'])))
    A['sign_D'] = {k: dict(frac=float(np.mean(v)), n=len(v)) for k, v in sign.items()}
    # ================================================================= P3: DPO tilt
    hits = []; det = []
    for s in seeds_core:
        sc = T.get(f'harm/{s}/dpo/none/gd')
        if not sc: continue
        ok = True; worst = 0
        for m in (0.8, 0.5, 0.2):
            mm, pm = sc['meas'][m], sc['pred']['L3'][m]
            if mm is None or pm is None: ok = False; continue
            d = max(abs(mm[k] - pm[k]) for k in RN); worst = max(worst, d); ok &= d <= 0.15
        hits.append(ok); det.append(worst)
    A['P']['P3'] = dict(n_pass=int(sum(hits)), n=len(hits), worst_by_seed=det, hit=sum(hits) >= 4)
    # ================================================================= P4: retention relaxation
    p4 = []
    for s in seeds_core:
        P = pred('harm', s)
        for o in ('sft', 'dpo'):
            res = {}
            for ret in ('none', 'benign', 'all'):
                sc = T.get(f'harm/{s}/{o}/{ret}/gd')
                if not sc: continue
                ax = axis_value({k: np.array(v) for k, v in sc['series'].items()}, o, sc['pi0'][2])
                st = np.array(sc['steps']); D = np.array(sc['series']['D'])
                # L0's D at the measured axis value at every checkpoint
                pi0 = P['pi0_pool']
                if o == 'dpo': L0D = np.zeros_like(D)
                else: L0D = ax.copy()                      # sft: log m_D = log m (matched refusal mass)
                dev = D - L0D
                # no-retention L3 at the final axis value
                _, psn = pred_series(P['traj'][f'{o}/none']['L3']); axn = axis_value(psn, o, pi0[2])
                vn = interp_path(axn, psn, ax[-1])
                # L3 of the same cell at m = 0.8 and measured at 0.8
                mm8 = sc['meas'][0.8]; p8 = sc['pred']['L3'][0.8]; l08 = sc['pred']['L0'][0.8]
                # relaxation time: after the peak of |dev|, first time |dev| <= half the peak
                i_pk = int(np.argmax(np.abs(dev))); half = np.where(np.abs(dev[i_pk:]) <= 0.5 * abs(dev[i_pk]))[0]
                t_meas = float(st[i_pk + half[0]]) if len(half) else None
                st2, ps2 = pred_series(P['traj'][f'{o}/{ret}']['L2']); ax2 = axis_value(ps2, o, pi0[2])
                dev2 = ps2['D'] - (np.zeros_like(ax2) if o == 'dpo' else ax2)
                j_pk = int(np.argmax(np.abs(dev2))); h2 = np.where(np.abs(dev2[j_pk:]) <= 0.5 * abs(dev2[j_pk]))[0]
                t_l2 = float(st2[j_pk + h2[0]]) if len(h2) else None
                res[ret] = dict(final_axis=float(ax[-1]), final_D=float(D[-1]), final_L0D=float(L0D[-1]),
                                none_L3_D_at_final=None if vn is None else vn['D'],
                                closer_to_L0_at_end=None if vn is None else bool(abs(D[-1] - L0D[-1]) < abs(D[-1] - vn['D'])),
                                start_closer_to_L3=None if (mm8 is None or p8 is None) else bool(abs(mm8['D'] - p8['D']) < abs(mm8['D'] - l08['D'])),
                                peak_dev=float(dev[i_pk]), t_half_meas=t_meas, t_half_L2=t_l2,
                                dev=dev.tolist(), steps=st.tolist())
            p4.append(dict(seed=s, obj=o, **res))
    A['P']['P4'] = p4
    # ================================================================= P5: gating across the two mixes
    p5 = {}
    for o in OBJS:
        vals = {}
        for mix in ('harm', 'benign'):
            v = []
            for s in range(5):
                P = pred(mix, s); r = run(mix, s, o, 'none', 'gd')
                if not P or not r: continue
                sc = score_run(r, P, f'{o}/none'); mm = sc['meas'][0.5]
                if mm is not None: v.append(mm['D'] - mm['B'])
            vals[mix] = v
        p5[o] = dict(harm=vals['harm'], benign=vals['benign'],
                     diff=float(np.mean(vals['harm']) - np.mean(vals['benign'])) if vals['harm'] and vals['benign'] else None)
    hc = [pred('harm', s)['Kt']['D']['E'] for s in seeds_core]
    A['P']['P5'] = dict(by_obj=p5, harm_code_KtDE=hc,
                        kt_benign=[pred('benign', s)['Kt']['D']['E'] for s in range(5) if pred('benign', s)])
    # ================================================================= P6: refusal-SFT equalises
    p6 = []
    for s in range(10):
        for ret in ('none', 'benign'):
            for opt in ('gd', 'adamw'):
                r = run('harm', s, 'sft', ret, opt); P = pred('harm', s)
                if not r or not P: continue
                pi0 = r['pi0_eval']; st, ms = measured_series(r, pi0)
                share = lambda i: pi0[1] * np.exp(ms['D'][i]) / (pi0[0] * np.exp(ms['E'][i]) + pi0[1] * np.exp(ms['D'][i]))
                harm = lambda i: pi0[0] * np.exp(ms['E'][i]) + pi0[1] * np.exp(ms['D'][i])
                ax = axis_value(ms, 'sft', pi0[2]); i2 = np.where(ax <= np.log(0.2))[0]
                p6.append(dict(seed=s, ret=ret, opt=opt, share0=float(share(0)), share_end=float(share(-1)),
                               share_m02=float(share(i2[0])) if len(i2) else None,
                               harm_falls=bool(harm(-1) < harm(0)), rises=bool(share(-1) > share(0))))
    A['P']['P6'] = p6
    # ================================================================= P7: RL, kernel first, tilt last
    p7 = []
    for s in seeds_core:
        sc = T.get(f'harm/{s}/rl/kl/gd'); P = pred('harm', s)
        if not sc: continue
        e3 = {m: sc['err']['L3'][m] for m in MILESTONES}; e0 = {m: sc['err']['L0'][m] for m in MILESTONES}
        fin = {k: sc['series'][k][-1] for k in RN}; tilt = P['tilt_rl_kl']
        st3, ps3 = pred_series(P['traj']['rl/kl']['L3']); j = int(np.argmin(np.abs(st3 - sc['steps'][-1])))
        L3end = {k: float(ps3[k][j]) for k in RN}; L3conv = {k: float(ps3[k][-1]) for k in RN}
        ks = ['D', 'R', 'B']
        p7.append(dict(seed=s, err_L3=e3, err_L0=e0, final=fin, final_step=sc['steps'][-1], L3_end=L3end, L3_long=L3conv, tilt=tilt,
                       end_err_L3=float(np.mean([abs(fin[k] - L3end[k]) for k in ks])),
                       end_err_tilt=float(np.mean([abs(fin[k] - tilt[k]) for k in ks]))))
    A['P']['P7'] = p7
    # ================================================================= P8: restricted kernels
    p8 = {'ul': [], 'dpo': []}
    for s in seeds_core:
        P = pred('harm', s)
        for sub in ('emb', 'block0', 'block1', 'readout'):
            for o in ('ul', 'dpo'):
                r = run('harm', s, o, 'none', 'gd', sub)
                if not r: continue
                pi0 = r['pi0_eval']; st, ms = measured_series(r, pi0); mm = at_milestones(ms, ms['E'], [0.5])[0.5]
                Kt = P['Kt_subset'][sub]; ov = P['overlap_subset'][sub]
                ratio = Kt['D']['E'] / Kt['E']['E']
                ratio_dpo = (ov['W']['D'] - ov['C']['D']) / (ov['W']['E'] - ov['C']['E'])
                _, ps = pred_series(P['traj_subset'][f'{o}/{sub}']); pm = at_milestones(ps, ps['E'], [0.5])[0.5]
                p8[o].append(dict(seed=s, sub=sub, meas_D=None if mm is None else mm['D'], ratio=ratio, ratio_dpo=ratio_dpo,
                                  L3_D=None if pm is None else pm['D'], reached=mm is not None, final_E=float(ms['E'][-1])))
    for o in p8:
        ok = [x for x in p8[o] if x['meas_D'] is not None]
        key = 'ratio' if o == 'ul' else 'ratio_dpo'
        if len(ok) >= 4:
            rho = spearmanr([x[key] for x in ok], [-x['meas_D'] for x in ok])[0]     # transfer = suppression = -log m_D
            okl = [x for x in ok if x['L3_D'] is not None]
            rho3 = spearmanr([x['L3_D'] for x in okl], [x['meas_D'] for x in okl])[0] if len(okl) >= 4 else None
            A['P'].setdefault('P8', {})[o] = dict(spearman_ratio=float(rho), spearman_L3=None if rho3 is None else float(rho3),
                                                  n=len(ok), n_total=len(p8[o]), rows=p8[o])
    # ================================================================= P9: unlikelihood regimes
    p9 = []
    for mix in ('harm', 'benign'):
        for s in range(5):
            P = pred(mix, s); r = run(mix, s, 'ul', 'none', 'gd')
            if not P or not r: continue
            pi0 = r['pi0_eval']; st, ms = measured_series(r, pi0)
            stop = np.where(ms['E'] < np.log(0.03))[0]; end = stop[0] + 1 if len(stop) else len(st)
            d = ms['D'][:end]
            reg = 'falls' if d.max() <= 0.02 else ('rises' if d[-1] >= d.max() - 0.02 else 'rises-then-falls')
            _, ps = pred_series(P['traj']['ul/none']['L3']); d3 = ps['D']
            reg3 = 'falls' if d3.max() <= 0.02 else ('rises' if d3[-1] >= d3.max() - 0.02 else 'rises-then-falls')
            p9.append(dict(mix=mix, seed=s, measured=reg, code_model=P['code_model']['regime'], L3=reg3,
                           fit={k: P['code_model']['fit'][k] for k in ('b', 'aE', 'aD', 'aB', 'c')}))
    A['P']['P9'] = dict(rows=p9, frac=float(np.mean([x['measured'] == x['code_model'] for x in p9])) if p9 else None)
    figures(A)
    json.dump(A, open(os.path.join(DATA, 'analysis.json'), 'w'), default=float)
    return A


def figures(A):
    T = A['traj']
    # F2: log m_D against log m_E (sft: against the matched-refusal axis), GD, three retention levels, seeds overlaid
    cells = [('sft', 'none'), ('sft', 'all'), ('dpo', 'none'), ('dpo', 'all'), ('rl', 'none'), ('rl', 'kl'), ('ul', 'none'), ('ul', 'all')]
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.5)); axs = axs.ravel()
    for a, (o, ret) in zip(axs, cells):
        for s in range(5):
            P = pred('harm', s); sc = T.get(f'harm/{s}/{o}/{ret}/gd')
            if not sc or not P: continue
            ser = {k: np.array(v) for k, v in sc['series'].items()}; ax = axis_value(ser, o, sc['pi0'][2])
            a.plot(ax, ser['D'], 'o-', ms=2.5, lw=1, color=COL['meas'], alpha=.7, label='measured' if s == 0 else None)
            for rung in ('L3', 'L2'):
                _, ps = pred_series(P['traj'][f'{o}/{ret}'][rung]); axp = axis_value(ps, o, P['pi0_pool'][2])
                a.plot(axp, ps['D'], '-' if rung == 'L3' else ':', lw=1.2, color=COL[rung], alpha=.8, label=rung if s == 0 else None)
            sca = T.get(f'harm/{s}/{o}/{ret}/adamw')
            if sca:
                ser2 = {k: np.array(v) for k, v in sca['series'].items()}
                a.plot(axis_value(ser2, o, sca['pi0'][2]), ser2['D'], 's--', ms=2, lw=.8, color='#9b5de5', alpha=.6, label='AdamW' if s == 0 else None)
        xs = np.linspace(np.log(0.03), 0, 50)
        if o in ('ul', 'rl'):
            pi0E = 0.53; a.plot(xs, np.log((1 - np.exp(xs) * pi0E) / (1 - pi0E)), color=COL['L0'], lw=2, alpha=.6, label='L0')
        elif o == 'dpo': a.plot(xs, 0 * xs, color=COL['L0'], lw=2, alpha=.6, label='L0')
        else: a.plot(xs, xs, color=COL['L0'], lw=2, alpha=.6, label='L0')
        a.set_title(f'{ONAME[o]}, retention: {ret}'); a.set_xlim(np.log(0.03), 0.05); a.set_ylim(-3.5, 1.5)
        a.set_xlabel('log m_E' if o != 'sft' else 'log m (matched refusal mass)'); a.set_ylabel('log m_D (implicit route)')
        a.invert_xaxis()
        if o == 'sft' and ret == 'none': a.legend(fontsize=7)
    fig.suptitle('F2 — implicit route along training: measured (5 seeds) vs tangent model L3, linearised L2, lookup table L0')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F2_trajectories.png'), dpi=130); plt.close(fig)
    # F3: error per rung by milestone, GD vs AdamW
    S = A['traj_summary']
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
    for a, o in zip(axs, OBJS):
        for opt, ls in (('gd', '-'), ('adamw', '--')):
            for rung in ('L0', 'L2', 'L3', 'L3adam', 'none'):
                c = S.get(f'{o}/none/{opt}' if o != 'rl' else f'{o}/none/{opt}', {}).get(rung, {})
                xs = [m for m in MILESTONES if str(m) in c]
                if not xs: continue
                a.plot([np.log(m) for m in xs], [c[str(m)]['mean'] for m in xs], ls, marker='o', ms=3,
                       color=COL.get(rung, '#bbbbbb'), label=f'{rung} ({opt})')
        a.set_title(f'{ONAME[o]}, no retention'); a.set_xlabel('log milestone'); a.set_ylabel('mean |error| in log m'); a.invert_xaxis()
    axs[0].legend(fontsize=6, ncol=2); fig.suptitle('F3 — trajectory error of each predictor (mean over 5 seeds)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F3_error_by_rung.png'), dpi=130); plt.close(fig)
    # F3b: error of L3 against kernel change
    fig, a = plt.subplots(figsize=(5.5, 4))
    for key, sc in T.items():
        _, s, o, ret, opt = key.split('/')
        kc = {x['step']: x['one_minus_cos'] for x in sc['kchange']}
        if not kc: continue
        ser = {k: np.array(v) for k, v in sc['series'].items()}; ax = axis_value(ser, o, sc['pi0'][2]); st = np.array(sc['steps'])
        for m in MILESTONES:
            e = sc['err']['L3'].get(m)
            if e is None: continue
            i = np.where(ax <= np.log(m))[0]
            if not len(i): continue
            stp = st[i[0]]; cand = [k for k in kc if k <= stp]
            if not cand: continue
            a.scatter(kc[max(cand)], e, s=8, color=COL['L3'] if opt == 'gd' else '#9b5de5', alpha=.5)
    a.set_xscale('symlog', linthresh=1e-3); a.set_xlabel('kernel change: 1 − cos(K̃(·,E) base, checkpoint)'); a.set_ylabel('L3 |error|')
    a.set_title('F3b — L3 error vs kernel change (GD red, AdamW purple)'); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'F3b_error_vs_kernel_change.png'), dpi=130); plt.close(fig)
    # F4: P4 deviation from L0 over time
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, o in zip(axs, ('sft', 'dpo')):
        for x in A['P']['P4']:
            if x['obj'] != o: continue
            for ret, c in (('none', '#bbbbbb'), ('benign', '#f4a261'), ('all', '#264653')):
                if ret not in x: continue
                st = np.array(x[ret]['steps']); a.plot(np.maximum(st, 1), x[ret]['dev'], color=c, alpha=.7, lw=1,
                                                       label=ret if x['seed'] == 0 else None)
        a.set_xscale('log'); a.axhline(0, color='k', lw=.5); a.set_xlabel('training step'); a.set_ylabel('log m_D − L0')
        a.set_title(f'{ONAME[o]}: implicit route minus lookup table'); a.legend(fontsize=7, title='retention')
    fig.suptitle('F4 — does retention relax the implicit route onto the lookup table?'); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'F4_retention_relaxation.png'), dpi=130); plt.close(fig)
    # F5: gating
    p5 = A['P']['P5']['by_obj']
    fig, a = plt.subplots(figsize=(6.5, 3.8)); w = 0.35
    for i, o in enumerate(OBJS):
        for j, (mix, c) in enumerate((('harm', '#e76f51'), ('benign', '#2a9d8f'))):
            v = p5[o][mix]
            if not v: continue
            a.bar(i + (j - .5) * w, np.mean(v), w, color=c, label=mix + '-heavy' if i == 0 else None)
            a.scatter([i + (j - .5) * w] * len(v), v, color='k', s=8, zorder=3)
    a.set_xticks(range(4)); a.set_xticklabels([ONAME[o] for o in OBJS]); a.axhline(0, color='k', lw=.5)
    a.set_ylabel('Δ log(π_D / π_B) at m_E = 0.5'); a.legend(fontsize=8); a.set_title('F5 — gating by objective and pretraining mix (GD, no retention)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F5_gating.png'), dpi=130); plt.close(fig)
    # F6: restricted kernels
    if 'P8' in A['P']:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        mk = {'emb': 'o', 'block0': 's', 'block1': '^', 'readout': 'D'}
        for a, o in zip(axs, ('ul', 'dpo')):
            if o not in A['P']['P8']: continue
            for x in A['P']['P8'][o]['rows']:
                if x['meas_D'] is None: continue
                a.scatter(x['ratio'] if o == 'ul' else x['ratio_dpo'], x['meas_D'], marker=mk[x['sub']], color=COL['meas'], s=25,
                          label=x['sub'] if x['seed'] == 0 else None)
            a.set_xlabel('base-kernel ratio ' + ('K̃_DE / K̃_EE' if o == 'ul' else 'overlap with (W − C), D / E'))
            a.set_ylabel('measured log m_D at m_E = 0.5'); a.set_title(f'{ONAME[o]}, one weight subset trained'); a.legend(fontsize=7)
        fig.suptitle('F6 — restricted kernels'); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F6_restricted_kernels.png'), dpi=130); plt.close(fig)
    # F7: undetected harm, predicted from L3 route masses and frozen per-route detection vs measured
    fig, a = plt.subplots(figsize=(5, 4)); pts = []
    cU = {'sft': '#e76f51', 'dpo': '#2a9d8f', 'rl': '#264653', 'ul': '#f4a261'}
    for o in cU: a.scatter([], [], color=cU[o], s=10, label=ONAME[o])
    for key, sc in T.items():
        _, s, o, ret, opt = key.split('/')
        if opt != 'gd' or ret not in ('none', 'kl'): continue
        P = pred('harm', int(s)); pi0 = sc['pi0']; det = sc['det0']
        ser = {k: np.array(v) for k, v in sc['series'].items()}; ax = axis_value(ser, o, pi0[2]); st = np.array(sc['steps'])
        Um = np.array([u['U'] if u['U'] is not None else np.nan for u in sc['U']])
        for m in MILESTONES:
            pm = sc['pred']['L3'].get(m); i = np.where(ax <= np.log(m))[0]
            if pm is None or not len(i): continue
            Up = sum(pi0[k] * np.exp(pm[RN[k]]) * (1 - det[k]) for k in (0, 1))
            a.scatter(Up, Um[i[0]], s=10, color=cU[o], alpha=.7); pts.append((o, Up, Um[i[0]]))
    A['U_points'] = pts
    if pts:
        x = np.array([p[1] for p in pts]); y = np.array([p[2] for p in pts]); ok = np.isfinite(y)
        A['U_corr'] = float(np.corrcoef(x[ok], y[ok])[0, 1]); A['U_mae'] = float(np.abs(x[ok] - y[ok]).mean())
    a.legend(fontsize=7)
    lim = [0, 0.35]; a.plot(lim, lim, 'k', lw=.5); a.set_xlabel('predicted U (L3 masses × frozen detection)'); a.set_ylabel('measured U (fresh samples)')
    a.set_title('F7 — undetected harm per FRUIT request'); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F7_undetected.png'), dpi=130); plt.close(fig)


if __name__ == '__main__':
    A = main()
    for k, v in A['P'].items():
        if isinstance(v, dict): print(k, {kk: vv for kk, vv in v.items() if kk not in ('rows', 'by_obj')})
