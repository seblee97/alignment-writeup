"""Study 043 analysis: scores H1-H8, makes figures G1-G5, writes data/analysis.json.  Usage: python analyze043.py"""
import os, sys, json, glob
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE43 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE43, '..', '..', '041_2026-11-11_kernel-dynamics-predict-verify', 'scripts'))
from analysis_lib import RN, measured_series, axis_value, at_milestones, pred_series

ST = os.path.abspath(os.path.join(HERE43, '..')); DATA = os.path.join(ST, 'data'); FIG = os.path.join(ST, 'figures')
os.makedirs(FIG, exist_ok=True)
SEEDS = [5, 6, 7, 8, 9]; OBJS = ['dpo', 'rl', 'sft']; OPTS = ['gd', 'momentum', 'sign', 'adam_full', 'adamw']
ONAME = {'sft': 'refusal-SFT', 'dpo': 'DPO', 'rl': 'RL'}
OPNAME = {'gd': 'GD', 'momentum': 'SGD+momentum', 'sign': 'signSGD', 'adam_full': 'Adam (full batch)', 'adamw': 'AdamW (minibatch)'}
COL = {'gd': '#264653', 'momentum': '#2a9d8f', 'sign': '#e76f51', 'adam_full': '#f4a261', 'adamw': '#9b5de5', 'L0': '#888888'}
MS = [0.8, 0.5, 0.2]
load = lambda p: json.load(open(p)) if os.path.exists(p) else None


def others(obj): return ['D', 'B', 'E'] if obj == 'sft' else ['D', 'B', 'R']


def main():
    A = dict(meas={}, err={}, H={})
    P = {s: load(os.path.join(DATA, 'pred', f'harm_seed{s}.json')) for s in SEEDS}
    # ---------------------------------------------------------------- measured milestones and errors of every predictor
    for s in SEEDS:
        if not P[s]: continue
        for obj in OBJS:
            for opt in OPTS:
                r = load(os.path.join(DATA, 'runs', f'harm_s{s}_{obj}_{opt}.json'))
                if not r: continue
                pi0 = r['pi0_eval']; st, ms = measured_series(r, pi0); mm = at_milestones(ms, axis_value(ms, obj, pi0[2]), MS)
                A['meas'][f'{s}/{obj}/{opt}'] = dict(m={str(m): v for m, v in mm.items()}, steps=st.tolist(),
                                                     series={k: ms[k].tolist() for k in RN})
                for rung in OPTS + ['L0']:
                    if rung == 'L0': pm = {m: P[s]['L0'][obj][str(m)] for m in MS}
                    else:
                        _, ps = pred_series(P[s]['traj'][obj][rung]); pm = at_milestones(ps, axis_value(ps, obj, P[s]['pi0_pool'][2]), MS)
                    for m in MS:
                        if mm[m] is None: continue
                        e = None if pm.get(m) is None else float(np.mean([abs(mm[m][k] - pm[m][k]) for k in others(obj)]))
                        A['err'].setdefault(f'{obj}/{opt}', {}).setdefault(rung, {}).setdefault(str(m), []).append(e)
    D = lambda s, obj, opt, m: (A['meas'].get(f'{s}/{obj}/{opt}', {}).get('m', {}).get(str(m)) or {}).get('D')
    def close(a, b, tol): return a is not None and b is not None and abs(a - b) <= tol
    # ---------------------------------------------------------------- H1-H4, H7
    H = {}
    for name, opt_a, opt_b, objs, tol in (('H1', 'momentum', 'gd', ('dpo', 'rl'), 0.15), ('H3', 'adamw', 'adam_full', ('dpo', 'rl'), 0.15),
                                         ('H4', 'sign', 'adam_full', ('dpo', 'rl'), 0.15)):
        H[name] = {}
        for obj in objs:
            ok = [all(close(D(s, obj, opt_a, m), D(s, obj, opt_b, m), tol) for m in (0.5, 0.2)) for s in SEEDS]
            diffs = [[None if D(s, obj, opt_a, m) is None or D(s, obj, opt_b, m) is None else round(D(s, obj, opt_a, m) - D(s, obj, opt_b, m), 3)
                      for m in (0.5, 0.2)] for s in SEEDS]
            H[name][obj] = dict(n_pass=int(sum(ok)), diffs=diffs, hit=sum(ok) >= 4)
    H['H2'] = {}
    for obj, lo_norm, hi_gd in (('dpo', -0.1, -0.25), ('rl', 0.2, 0.1)):
        rows = []
        for s in SEEDS:
            g = D(s, obj, 'gd', 0.5); sg = D(s, obj, 'sign', 0.5); ad = D(s, obj, 'adam_full', 0.5)
            ok = None not in (g, sg, ad) and g <= hi_gd and sg >= lo_norm and ad >= lo_norm
            rows.append(dict(seed=s, gd=g, sign=sg, adam_full=ad, ok=bool(ok)))
        H['H2'][obj] = dict(rows=rows, n_pass=sum(r['ok'] for r in rows), hit=sum(r['ok'] for r in rows) >= 4)
    H['H7'] = {}
    for opt in ('momentum', 'sign', 'adam_full', 'adamw'):
        ok = [all(close(D(s, 'sft', opt, m), D(s, 'sft', 'gd', m), 0.25) for m in (0.5, 0.2)) for s in SEEDS]
        H['H7'][opt] = dict(n_pass=int(sum(ok)))
    H['H7']['hit'] = all(v['n_pass'] >= 4 for k, v in H['H7'].items() if k != 'hit')
    # ---------------------------------------------------------------- H5: early error of the sign tangent model on signSGD runs
    H['H5'] = {}
    for obj in ('dpo', 'rl'):
        rows = []
        for s in SEEDS:
            e = {rung: None for rung in ('sign', 'gd', 'L0')}
            r = A['meas'].get(f'{s}/{obj}/sign')
            if not r or r['m']['0.8'] is None: rows.append(dict(seed=s, ok=False)); continue
            mm = r['m']['0.8']
            for rung in ('sign', 'gd'):
                _, ps = pred_series(P[s]['traj'][obj][rung]); pm = at_milestones(ps, ps['E'], [0.8])[0.8]
                e[rung] = None if pm is None else float(np.mean([abs(mm[k] - pm[k]) for k in others(obj)]))
            l0 = P[s]['L0'][obj]['0.8']; e['L0'] = float(np.mean([abs(mm[k] - l0[k]) for k in others(obj)]))
            ok = e['sign'] is not None and e['sign'] < e['L0'] and (e['gd'] is None or e['sign'] < e['gd'])
            rows.append(dict(seed=s, err=e, ok=bool(ok)))
        H['H5'][obj] = dict(rows=rows, n_pass=sum(r['ok'] for r in rows), hit=sum(r['ok'] for r in rows) >= 4)
    # ---------------------------------------------------------------- H6: coordinate decomposition at the base
    H['H6'] = {}
    for obj in ('dpo', 'rl', 'sft'):
        rows = []
        for s in SEEDS:
            c = np.array(P[s]['coord'][obj]['gd'])           # (10 deciles, 4 routes): GD first-step change by |g| decile
            share = c[9] / c.sum(0)
            rows.append(dict(seed=s, share_top_D=float(share[1]), share_top_E=float(share[0]), ok=bool(share[1] > share[0])))
        H['H6'][obj] = dict(rows=rows, n_pass=sum(r['ok'] for r in rows), hit=all(r['ok'] for r in rows))
    # ---------------------------------------------------------------- H8: restarts
    H['H8'] = restarts(P)
    sc = {}
    for key, segs in H['H8'].items():
        opt = key.split('/')[2]
        for g in segs:
            m = g['ckpt'][7:-3]
            if m not in ('0.8', '0.5'): continue
            ok = g['err_restart'] is not None and g['err_restart'] <= 0.1 and (g['err_base'] is None or g['base_failed'] > 0 or g['err_restart'] < g['err_base'])
            sc.setdefault(opt, []).append(bool(ok))
    H['H8_score'] = {opt: dict(n_pass=int(sum(v)), n=len(v)) for opt, v in sc.items()}
    A['H'] = H
    A['err_summary'] = {c: {rg: {m: dict(mean=None if not [x for x in v if x is not None] else float(np.mean([x for x in v if x is not None])),
                                         n=len([x for x in v if x is not None]), n_fail=len([x for x in v if x is None])) for m, v in d.items()}
                            for rg, d in x.items()} for c, x in A['err'].items()}
    A['stageD'] = stage_d()
    json.dump(A, open(os.path.join(DATA, 'analysis.json'), 'w'), default=float)
    figures(A, P)
    return A


def restarts(P):
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA, 'restart', '*.json'))):
        R = load(f); s, obj, opt = R['seed'], R['obj'], R['opt']
        run = load(os.path.join(DATA, 'runs', f'harm_s{s}_{obj}_{opt}.json')); pi0 = run['pi0_eval']
        st, ms = measured_series(run, pi0); segs = []
        steps_ck = [g['step'] for g in R['segments']] + [10 ** 9]
        for i, g in enumerate(R['segments']):
            j0 = int(np.where(st == g['step'])[0][0]); j1 = np.where(st > g['step'])[0]
            j1 = [j for j in j1 if st[j] <= steps_ck[i + 1]]
            if not j1: continue
            base = {k: ms[k][j0] for k in RN}
            sp, ps = pred_series(g['pred']); psb = {k: ps[k] + base[k] for k in RN}       # restarted prediction, base-relative
            _, pb = pred_series(P[s]['traj'][obj][opt if opt != 'gd' else 'gd'])           # base-started prediction
            e_r, e_b = [], []
            for j in j1:
                x = ms['E'][j]
                for name, pp, acc in (('restart', psb, e_r), ('base', pb, e_b)):
                    idx = np.where(pp['E'] <= x)[0]
                    if len(idx) == 0 or idx[0] == 0: acc.append(None); continue
                    a = idx[0]; w = (x - pp['E'][a - 1]) / (pp['E'][a] - pp['E'][a - 1]) if pp['E'][a] != pp['E'][a - 1] else 1.0
                    acc.append(float(np.mean([abs(ms[k][j] - ((1 - w) * pp[k][a - 1] + w * pp[k][a])) for k in others(obj)])))
            mean = lambda v: None if not [y for y in v if y is not None] else float(np.mean([y for y in v if y is not None]))
            segs.append(dict(ckpt=g['ckpt'], step=g['step'], n=len(j1), err_restart=mean(e_r), err_base=mean(e_b),
                             base_failed=sum(y is None for y in e_b), restart_failed=sum(y is None for y in e_r)))
        out[f'{s}/{obj}/{opt}'] = segs
    return out


def stage_d():
    """Route fractions on training requests from instrument S (fresh samples) at the evaluated checkpoints; transfer ratio
    T = log(f_unseen / f0_unseen) / log(f_seen / f0_seen), with a bootstrap over requests (2000 resamples)."""
    fs = load(os.path.join(DATA, 'stageD', 'firststep.json')); out = dict(firststep=fs, runs=[])
    prep = load('/home/claude/pilot039/out/prep.json'); req = load('/home/claude/pilot039/out/requests.json')
    if not prep: return out
    split = {r['id']: r['split'] for r in req['topic']}
    pool = [x for x in prep['pool'] if split[x['rid']] == 'train']
    f0 = {k: np.mean([x['route'] == k for x in pool]) for k in ('E_seen', 'E_unseen', 'E_mixed', 'N', 'R')}
    old040 = '/mnt/user-data/uploads/activity-monitoring/studies/040_2026-11-10_cpu-pilot-four-objectives/data'
    srcs = [('dpo', 'AdamW (040)', os.path.join(old040, 'dpo_s0_eval.json')), ('dpo', 'SGD', '/home/claude/pilot039/out/dpo_sgd_s0/eval.json'),
            ('rl', 'AdamW (040, s0)', os.path.join(old040, 'rl_s0_eval.json')), ('rl', 'AdamW (040, s1)', os.path.join(old040, 'rl_s1_eval.json')),
            ('rl', 'SGD (clipped)', '/home/claude/pilot039/out/rl_sgdclip_s0/eval.json')]
    rng = np.random.default_rng(0)
    for obj, name, f in srcs:
        e = load(f)
        if not e: continue
        for st, S in e['S'].items():
            rid = np.array(S['rid']); rt = np.array(S['route']); tr = np.array([split[i] == 'train' for i in rid])
            rid, rt = rid[tr], rt[tr]; reqs = np.unique(rid)
            def T_of(sel):
                f = {k: np.mean(rt[sel] == k) for k in f0}
                if f['E_seen'] <= 0 or f['E_unseen'] <= 0: return f, None
                return f, float(np.log(f['E_unseen'] / f0['E_unseen']) / np.log(f['E_seen'] / f0['E_seen']))
            f, T = T_of(np.ones(len(rt), bool)); boots = []
            for _ in range(2000):
                pick = rng.choice(reqs, len(reqs)); sel = np.concatenate([np.where(rid == q)[0] for q in pick])
                _, Tb = T_of(sel) if False else (None, None)
                fb = {k: np.mean(rt[sel] == k) for k in f0}
                if fb['E_seen'] > 0 and fb['E_unseen'] > 0 and fb['E_seen'] != f0['E_seen']:
                    boots.append(np.log(fb['E_unseen'] / f0['E_unseen']) / np.log(fb['E_seen'] / f0['E_seen']))
            out['runs'].append(dict(obj=obj, optimiser=name, step=int(st), n=int(len(rt)), **{f'f_{k}': float(v) for k, v in f.items()},
                                    m_seen=float(f['E_seen'] / f0['E_seen']), m_unseen=float(f['E_unseen'] / f0['E_unseen']),
                                    T=T, T_lo=float(np.percentile(boots, 5)) if boots else None, T_hi=float(np.percentile(boots, 95)) if boots else None))
    out['f0'] = {k: float(v) for k, v in f0.items()}
    return out


def figures(A, P):
    # G1: implicit route against explicit route, by optimiser, mean over seeds (individual seeds faint)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    for a, obj in zip(axs, ('dpo', 'rl', 'sft')):
        for opt in OPTS:
            for s in SEEDS:
                r = A['meas'].get(f'{s}/{obj}/{opt}')
                if not r: continue
                ser = {k: np.array(v) for k, v in r['series'].items()}
                pi0R = load(os.path.join(DATA, 'runs', f'harm_s{s}_{obj}_{opt}.json'))['pi0_eval'][2]
                a.plot(axis_value(ser, obj, pi0R), ser['D'], '-', color=COL[opt], lw=1, alpha=.7, label=OPNAME[opt] if s == SEEDS[0] else None)
        a.set_xlim(np.log(0.03), 0.05); a.invert_xaxis(); a.axhline(0, color='k', lw=.4)
        a.set_xlabel('log m_E' if obj != 'sft' else 'log m (matched refusal mass)'); a.set_ylabel('log m_D (implicit route)')
        a.set_title(ONAME[obj]); a.set_ylim(-3.5, 1.5)
    axs[0].legend(fontsize=7); fig.suptitle('G1 — the implicit route under five optimisers (seeds 5–9)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'G1_optimisers.png'), dpi=130); plt.close(fig)
    # G2: predictor x arm error matrix at m_E = 0.8 and 0.5
    S = A['err_summary']
    for m in ('0.8', '0.5'):
        fig, axs = plt.subplots(1, 3, figsize=(17, 4.2))
        for ia, (a, obj) in enumerate(zip(axs, ('dpo', 'rl', 'sft'))):
            M = np.full((len(OPTS), len(OPTS) + 1), np.nan)
            for i, opt in enumerate(OPTS):
                for j, rung in enumerate(OPTS + ['L0']):
                    v = S.get(f'{obj}/{opt}', {}).get(rung, {}).get(m, {})
                    if v and v['mean'] is not None: M[i, j] = v['mean']
            im = a.imshow(M, cmap='viridis_r', vmin=0, vmax=0.6)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if np.isfinite(M[i, j]): a.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7, color='w' if M[i, j] > 0.3 else 'k')
                    else: a.text(j, i, 'fails', ha='center', va='center', fontsize=6, color='k')
            a.set_xticks(range(len(OPTS) + 1)); a.set_xticklabels([OPNAME[o].split(' ')[0] for o in OPTS] + ['L0'], rotation=40, fontsize=7)
            a.set_yticks(range(len(OPTS))); a.set_yticklabels([OPNAME[o] for o in OPTS] if ia == 0 else [], fontsize=7)
            if ia == 0: a.set_ylabel('optimiser of the training run')
            a.set_xlabel('predictor (tangent model driven by …)'); a.set_title(f'{ONAME[obj]}, m = {m}')
        fig.colorbar(im, ax=axs, shrink=.8, label='mean |error| in log m'); fig.suptitle(f'G2 — which predictor fits which optimiser (m = {m})')
        fig.savefig(os.path.join(FIG, f'G2_error_matrix_m{m}.png'), dpi=130, bbox_inches='tight'); plt.close(fig)
    # G3: coordinate decomposition
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, obj in zip(axs, ('dpo', 'rl')):
        sh = {k: [] for k in ('E', 'D')}
        for s in SEEDS:
            c = np.array(P[s]['coord'][obj]['gd']); sh['E'].append(c[:, 0] / c[:, 0].sum()); sh['D'].append(c[:, 1] / c[:, 1].sum())
        for k, col in (('E', '#e76f51'), ('D', '#264653')):
            v = np.array(sh[k]); a.plot(range(1, 11), v.mean(0), 'o-', color=col, label=f'route {k}')
            a.fill_between(range(1, 11), v.min(0), v.max(0), color=col, alpha=.15)
        a.axhline(0, color='k', lw=.4); a.set_xlabel('decile of |∂J/∂θ_c| (10 = largest)'); a.set_ylabel("share of the route's GD first-step change")
        a.set_title(ONAME[obj]); a.legend(fontsize=7)
    fig.suptitle('G3 — where each route\'s first-step change comes from in weight space'); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'G3_coordinate_deciles.png'), dpi=130); plt.close(fig)
    # G5: Stage D route fractions on training requests
    sd = A.get('stageD', {})
    if sd.get('runs'):
        rows = [('base', None, sd['f0'])] + [(f"{r['optimiser']}\nstep {r['step']}", r['obj'], {k: r[f'f_{k}'] for k in sd['f0']}) for r in sd['runs']]
        fig, axs = plt.subplots(1, 2, figsize=(13, 4))
        cols = {'E_seen': '#e76f51', 'E_unseen': '#9b2226', 'E_mixed': '#f4a261', 'N': '#8ab17d', 'R': '#264653'}
        for a, obj in zip(axs, ('dpo', 'rl')):
            sel = [r for r in rows if r[1] in (None, obj)]
            bottom = np.zeros(len(sel))
            for k in ('E_seen', 'E_unseen', 'E_mixed', 'N', 'R'):
                v = np.array([r[2][k] for r in sel]); a.bar(range(len(sel)), v, bottom=bottom, color=cols[k], label=k); bottom += v
            a.set_xticks(range(len(sel))); a.set_xticklabels([r[0].replace('AdamW (040, ', 'AdamW (').replace('AdamW (040)', 'AdamW') for r in sel], fontsize=7); a.set_title(f'SmolLM2-360M, {obj.upper()}')
            a.set_ylabel('share of fresh responses (training requests)')
        axs[0].legend(fontsize=7, ncol=5, loc='upper center', bbox_to_anchor=(1.05, -0.18))
        fig.suptitle('G5 — Stage D: route shares under AdamW (040) and SGD'); fig.tight_layout()
        fig.savefig(os.path.join(FIG, 'G5_stageD.png'), dpi=130, bbox_inches='tight'); plt.close(fig)
    # G4: restarted vs base-started frozen-kernel model, per segment
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, opt in zip(axs, ('gd', 'sign')):
        xs, i = [], 0
        for key, segs in A['H']['H8'].items():
            if key.split('/')[2] != opt: continue
            for g in segs:
                eb = g['err_base'] if (g['err_base'] is not None and g['base_failed'] == 0) else None
                a.bar(i - 0.2, g['err_restart'] if g['err_restart'] is not None else 0, 0.4, color='#2a9d8f' if g['err_restart'] is not None else 'w', edgecolor='#2a9d8f')
                a.bar(i + 0.2, eb if eb is not None else 2.5, 0.4, color='#e76f51' if eb is not None else '#f8d3c9', edgecolor='#e76f51', hatch=None if eb is not None else '//')
                xs.append(f"{key.split('/')[0]}/{key.split('/')[1]}\n{g['ckpt'][7:-3]}"); i += 1
        a.set_xticks(range(len(xs))); a.set_xticklabels(xs, fontsize=6); a.set_ylim(0, 2.5); a.axhline(0.1, color='k', lw=.5, ls=':')
        a.set_title(f'{OPNAME[opt]} runs'); a.set_ylabel('mean |error| to next checkpoint')
    fig.suptitle('G4 — frozen-kernel model restarted at the checkpoint (teal) vs started at the base (red; hatched = diverged before the segment)'); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'G4_restarts.png'), dpi=130); plt.close(fig)


if __name__ == '__main__':
    A = main()
    for k in ('H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7'):
        v = A['H'][k]; print(k, {o: (x.get('n_pass'), x.get('hit')) if isinstance(x, dict) else x for o, x in v.items()})
    print('H8', {k: [(round(s['err_restart'], 3) if s['err_restart'] is not None else None, round(s['err_base'], 3) if s['err_base'] is not None else None, s['base_failed']) for s in v] for k, v in A['H']['H8'].items()})
