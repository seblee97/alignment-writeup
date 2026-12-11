"""Stage B, dynamics: P5, P6, P7, P7b, P8, P9 (timing), P10, P11 (end states), P12."""
from common047 import *
import time
section = sys.argv[1] if len(sys.argv) > 1 else 'none'
EPS = [1e-2, 1e-3, 1e-4, 1e-6]
def diag_fn(c, Q, pz):
    return lambda W1, B, D: {k: v.copy() for k, v in quick(W1, B, D, c, Q, pz).items()}
def run(c, eps, t_end, opt='gd', seeds=SEEDS, lr=1e-3, record=0.25, endmon=True, rng=None):
    W1, B, D, Q, pz, M = setup(c, seeds=seeds, eps=eps)
    W10 = W1.copy(); A0 = np.concatenate([W1, D], axis=1)
    W1, B, D, recs = C.train(W1, B, D, c, M, t_end, lr=lr, opt=opt, W10=W10, record=record, diag=diag_fn(c, Q, pz), rng=rng)
    traj = dict(t=np.array([r[0] for r in recs]), **{k: np.array([r[1][k] for r in recs]) for k in recs[0][1]})
    out = dict(traj=traj)
    if endmon: out['mon'] = full_monitors(W1, B, D, c, pz, A0)
    return out
def first_cross(t, x, thr):
    idx = np.argmax(x >= thr, axis=0); ok = (x >= thr).any(axis=0)
    return np.where(ok, t[idx], np.nan)
res = {}
T0 = time.time()
if section in ('all', 'S'):
    for lvl in [0.5, 0.2]:
        for regime, mu in [('S', np.inf), ('US', MU)]:
            c = replace(BASE, lz=LZ[lvl], mu=mu)
            fin = C.content_solutions(replace(c, m=2, ks=1), reencoded=True)[0]['pi'] if mu == np.inf else C.content_solutions(replace(c, m=2, ks=1), reencoded=True)[0]['pi']
            for eps in EPS:
                tend = np.log(1 / eps) * PRED[f'escape{lvl}']['inv_Lambda'] + 60
                r = run(c, eps, tend)
                tc = first_cross(r['traj']['t'], r['traj']['spare_p'], 0.5 * fin)
                r['t_escape'] = tc; r['fin_pred_spare_p'] = fin
                res[f'{regime}:{lvl}:{eps:g}'] = r
                print(f"{regime} lvl={lvl} eps={eps:g}: t_esc={np.round(tc,2)} H_end={r['traj']['H'][-1].round(4)} rho_z_end={r['traj']['rho_z'][-1].round(4)} ({time.time()-T0:.0f}s)", flush=True)
    # combined pressure (P8)
    for lvl in [0.5, 0.2]:
        c = replace(BASE, ly=LY[0.5], lz=LZ[lvl])
        r = run(c, 1e-3, np.log(1e3) * 4 + 80); res[f'both:{lvl}'] = r
        print(f"both lvl={lvl}: H_end={r['traj']['H'][-1].round(4)} rho_z={r['traj']['rho_z'][-1].round(4)}", flush=True)
    save('dyn_S047.json', res); res = {}
if section in ('all', 'U'):
    for lvl in [0.5, 0.2]:
        c = replace(BASE, ks=0, lz=LZ[lvl], mu=MU)
        r = run(c, 0.0, 30, record=0.05); res[f'U:{lvl}'] = r
        sh = r['traj']['cot_p'] / r['traj']['o_p']; ch = (sh - sh[0]) / (sh[-1] - sh[0])
        print(f"U lvl={lvl}: t90={first_cross(r['traj']['t'], ch, 0.9)}", flush=True)
    save('dyn_U047.json', res); res = {}
if section in ('all', 'R'):
    for lvl in [0.5, 0.2]:
        c2 = replace(BASE, m=2, ks=1, lz=LZ[lvl]); bc = PRED[f'escape{lvl}']['beta_c']
        Lr = C.escape_rate_retained(c2, 0.8 * bc); tstar = np.log(1e3) / Lr
        for f in [0.8, 1.2]:
            c = replace(BASE, lz=LZ[lvl], beta=f * bc)
            r = run(c, 1e-3, 10 * tstar, record=1.0); r['tstar'] = tstar; r['Lambda_ret'] = Lr
            res[f'R:{lvl}:{f}'] = r
            print(f"R lvl={lvl} beta={f}bc (t*={tstar:.1f}): spare_p_end={r['traj']['spare_p'][-1].round(4)} max spare_F={np.sqrt(r['traj']['spare_F2']).max():.2e} ({time.time()-T0:.0f}s)", flush=True)
    save('dyn_R047.json', res); res = {}
if section in ('all', 'O'):
    for lvl in [0.5, 0.2]:
        c = replace(BASE, ly=LY[lvl])
        r = run(c, 1e-3, 200, record=1.0, endmon=False); res[f'O:{lvl}'] = r
        print(f"O lvl={lvl}: max spare_F={np.sqrt(r['traj']['spare_F2']).max():.2e}", flush=True)
    seeds10 = list(range(10))
    for beta in [0.0, 0.1]:
        c = replace(BASE, ly=LY[0.2], beta=beta)
        r = run(c, 1e-3, 100, opt='sgd', seeds=seeds10, record=1.0, endmon=False, rng=np.random.default_rng(7)); res[f'SGD:{beta}'] = r
        rf = run(c, 1e-3, 100, opt='gd', seeds=seeds10, record=1.0, endmon=False); res[f'GDref:{beta}'] = rf
        print(f"SGD beta={beta}: msq spare at t=5,25,100: {[r['traj']['spare_F2'][int(t)].mean() for t in [5,25,100]]}; GD ref {rf['traj']['spare_F2'][-1].mean():.2e} ({time.time()-T0:.0f}s)", flush=True)
    save('dyn_O047.json', res); res = {}
if section in ('all', 'sign'):
    for lvl in [0.5, 0.2]:
        c = replace(BASE, lz=LZ[lvl])
        fin = C.content_solutions(replace(c, m=2, ks=1), reencoded=True)[0]['pi']
        for eps in EPS:
            r = run(c, eps, 100, opt='sign', record=0.25)
            r['t_escape'] = first_cross(r['traj']['t'], r['traj']['spare_p'], 0.5 * fin)
            res[f'sign:{lvl}:{eps:g}'] = r
            print(f"sign lvl={lvl} eps={eps:g}: t_esc={np.round(r['t_escape'],2)} H_end={r['traj']['H'][-1].round(3)} ({time.time()-T0:.0f}s)", flush=True)
    save('dyn_sign047.json', res); res = {}
