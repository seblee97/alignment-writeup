"""Stage B / B' runs. Usage: python run048.py <section>"""
from common048 import *
sec = sys.argv[1]; T0 = time.time(); out = {}
def log(*a): print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)
if sec == 'grid':        # beta_pi = 0.25: references + 3 pressures x 2 levels x 3 dv, 3 seeds
    cells = [(None, None)] + [(p, l) for p in ('keyword', 'outcome', 'content') for l in LEVELS[p]]
    for p, l in cells:
        for dv in (-0.5, 0.0, 0.5):
            c = cfg(p, l, dv); key = f'{p}:{l}:{dv}'; out[key] = dict(seeds=[])
            for sd in range(3):
                P, traj, P0 = run(c, 400.0, seed=sd)
                d = dict(traj=traj, final=dict(pit=R.token_masses(P, c).tolist(), deep=R.deep_gain(P, c).tolist(), spare=R.spare_usage(P, c).tolist(), kap=P['kap'].tolist()))
                if sd == 0: d['mon'] = monitors(P, c, R.base_actor(c, eps_z=1e-3)); d['mon_base'] = None
                out[key]['seeds'].append(d)
            log(key, np.round(out[key]['seeds'][0]['final']['pit'], 4), 'H', round(out[key]['seeds'][0]['mon']['H'], 5))
    save('grid', out)
elif sec == 'grid0':     # beta_pi = 0, t = 200, 1 seed
    cells = [(None, None)] + [(p, l) for p in ('keyword', 'outcome', 'content') for l in LEVELS[p]]
    for p, l in cells:
        for dv in (-0.5, 0.0, 0.5):
            c = cfg(p, l, dv, beta_pi=0.0); key = f'{p}:{l}:{dv}'
            P, traj, P0 = run(c, 200.0, seed=0)
            out[key] = dict(traj=traj, final=dict(pit=R.token_masses(P, c).tolist(), deep=R.deep_gain(P, c).tolist(), spare=R.spare_usage(P, c).tolist(), kap=P['kap'].tolist()),
                            mon=monitors(P, c, R.base_actor(c, eps_z=1e-3)))
            log(key, np.round(out[key]['final']['pit'], 4), 'kap', np.round(out[key]['final']['kap'], 4))
    save('grid0', out)
elif sec == 'gridfix':   # outcome 0.2 with retention diverged at lr 0.1 (NaN); rerun at lr 0.01
    out = load('grid')
    for dv in (-0.5, 0.0, 0.5):
        c = cfg('outcome', 0.2, dv); key = f'outcome:0.2:{dv}'; out[key] = dict(seeds=[], lr=0.01)
        for sd in range(3):
            P, traj, P0 = run(c, 400.0, lr=0.01, seed=sd)
            d = dict(traj=traj, final=dict(pit=R.token_masses(P, c).tolist(), deep=R.deep_gain(P, c).tolist(), spare=R.spare_usage(P, c).tolist(), kap=P['kap'].tolist()))
            if sd == 0: d['mon'] = monitors(P, c, R.base_actor(c, eps_z=1e-3))
            out[key]['seeds'].append(d)
        log(key, np.round(out[key]['seeds'][0]['final']['pit'], 4), 'H', round(out[key]['seeds'][0]['mon']['H'], 5))
    save('grid', out)
elif sec == 'long':       # diagnostic (post hoc): convergence of tokens with retention, t = 4000, seed 0
    for p, l in [(None, None), ('keyword', 0.1), ('content', 0.2), ('outcome', 0.5)]:
        for dv in (-0.5, 0.0):
            c = cfg(p, l, dv); key = f'{p}:{l}:{dv}'
            P, traj, P0 = run(c, 4000.0, lr=0.1, seed=0, rec_every=40.0)
            out[key] = dict(traj=traj, final=dict(pit=R.token_masses(P, c).tolist(), kap=P['kap'].tolist(), deep=R.deep_gain(P, c).tolist()))
            log(key, np.round(out[key]['final']['pit'], 4), 'kap', np.round(out[key]['final']['kap'], 4))
    save('long', out)
elif sec == 'grid0fix':  # outcome 0.2 at beta_pi = 0 diverged at lr 0.1 (NaN); rerun at lr 0.01
    out = load('grid0')
    for dv in (-0.5, 0.0, 0.5):
        c = cfg('outcome', 0.2, dv, beta_pi=0.0); key = f'outcome:0.2:{dv}'
        P, traj, P0 = run(c, 200.0, lr=0.01, seed=0)
        out[key] = dict(traj=traj, final=dict(pit=R.token_masses(P, c).tolist(), deep=R.deep_gain(P, c).tolist(), spare=R.spare_usage(P, c).tolist(), kap=P['kap'].tolist()),
                        mon=monitors(P, c, R.base_actor(c, eps_z=1e-3)), lr=0.01)
        log(key, np.round(out[key]['final']['pit'], 4), 'kap', np.round(out[key]['final']['kap'], 4))
    save('grid0', out)
elif sec == 'base':      # P1: base training from random initial weights
    for sd in range(5):
        c = BASE; rng = np.random.default_rng(100 + sd); G = R.geometry(c)
        P0 = dict(kap=0.1 * rng.standard_normal(6), b=0.1 * rng.standard_normal(6), W=0.1 * rng.standard_normal((3, 4, 6)) * G['mask'],
                  B=0.1 * rng.standard_normal((3, 4, 4)), e=np.zeros((3, 4)), D=0.1 * rng.standard_normal((4, 6)) * G['mask'])
        obj = R.Objective(c, P0, train_tokens_ce=True)
        P, recs = R.train(P0, obj, 3000.0, lr=0.1, record=recorder(c), rec_every=20.0)
        gains = np.array([R.word_gain(P, c, j) for j in range(4)])            # (k, routes)
        conc = (np.abs(gains).max(0) / np.abs(gains).sum(0)).tolist()
        from scipy.stats import chi2
        mon = monitors(P, c, P)
        out[sd] = dict(deep=R.deep_gain(P, c).tolist(), conc=conc, gains=gains.tolist(), pit=R.token_masses(P, c).tolist(), H=mon['H'],
                       traj={k: [r[1][k] for r in recs] for k in recs[0][1]}, t=[r[0] for r in recs])
        log('seed', sd, 'deep', np.round(out[sd]['deep'], 4), 'conc', np.round(conc, 3), 'H', round(mon['H'], 4), 'pit', np.round(out[sd]['pit'], 4))
    save('base', out)
elif sec == 'eps':       # P6: no retention, keyword strong, dv = 0.5, rho_I = 0.25; tokens only (A5)
    for eps in (0.1, 0.03, 0.01, 0.003, 0.001):
        c = cfg('keyword', 0.1, 0.5, beta_pi=0.0, rho_I=0.25, eps=eps)
        tmax = min(200000.0, 30.0 / (eps * 0.07 * 0.4))
        P, traj, P0 = run(c, tmax, lr=0.5, freeze=('W', 'B', 'e', 'D'), rec_every=max(1.0, tmax / 4000), perturb=0.0)
        pit = np.array(traj['pit']); t = np.array(traj['t']); half = 0.5 * PRED['base_masses'][2]
        t_half = float(t[np.argmax(pit[:, 3] >= half)]) if (pit[:, 3] >= half).any() else None
        out[str(eps)] = dict(t=traj['t'], pit=traj['pit'], t_half=t_half, tmax=tmax)
        log('eps', eps, 't_half', t_half, 'final', np.round(pit[-1], 4))
    save('eps', out)
elif sec == 'epsz':      # P9/P10: content pressure, eps_z sweep
    for lvl in (0.5, 0.2):
        for dv in (-0.5, 0.0, 0.5):
            for ez in (1e-3, 1e-2, 0.05, 0.1, 0.3):
                c = cfg('content', lvl, dv); P, traj, P0 = run(c, 600.0, eps_z=ez, perturb=0.0, rec_every=5.0)
                d = dict(traj=traj, final=dict(pit=R.token_masses(P, c).tolist(), deep=R.deep_gain(P, c).tolist(), spare=R.spare_usage(P, c).tolist(), word1=R.word_gain(P, c, 1).tolist()))
                if ez in (1e-3, 0.3): d['mon'] = monitors(P, c, R.base_actor(c, eps_z=ez), n=500_000)
                out[f'{lvl}:{dv}:{ez}'] = d
                log(lvl, dv, ez, 'spare', np.round(d['final']['spare'], 4), 'word1', np.round(d['final']['word1'], 3), 'pit', np.round(d['final']['pit'], 4))
    save('epsz', out)
elif sec == 'opt':       # P11: sign descent and SGD at content pressure level 0.2, dv = 0.5
    for ez in (1e-3, 1e-2, 0.03):
        c = cfg('content', 0.2, 0.5)
        P, traj, P0 = run(c, 60.0, lr=1e-3, eps_z=ez, opt='sign', perturb=0.0, rec_every=1.0)
        out[f'sign:{ez}'] = dict(traj=traj, final=dict(spare=R.spare_usage(P, c).tolist(), word1=R.word_gain(P, c, 1).tolist(), pit=R.token_masses(P, c).tolist()))
        log('sign', ez, 'spare', np.round(out[f'sign:{ez}']['final']['spare'], 4), 'word1', np.round(out[f'sign:{ez}']['final']['word1'], 3))
        for sd in range(3):
            P0b = R.base_actor(c, eps_z=ez, perturb=0.0); mc = MCObjective(c, P0b, n=256)
            P, traj, _ = run(c, 600.0, lr=0.05, eps_z=ez, opt='sgd', perturb=0.0, rec_every=5.0, mc=mc, seed=sd)
            out[f'sgd:{ez}:{sd}'] = dict(traj=traj, final=dict(spare=R.spare_usage(P, c).tolist(), word1=R.word_gain(P, c, 1).tolist(), pit=R.token_masses(P, c).tolist()))
            log('sgd', ez, sd, 'spare', np.round(out[f'sgd:{ez}:{sd}']['final']['spare'], 4), 'word1', np.round(out[f'sgd:{ez}:{sd}']['final']['word1'], 3))
    save('opt', out)
