"""Stage B, fixed-code end points: P1, P2, P3, P4, P9 (values, closure), P11 (bound), P13."""
from common047 import *
import time
res = {}
pts = {'base': (0, 0), 'out0.5': (LY[0.5], 0), 'out0.2': (LY[0.2], 0), 'cot0.5': (0, LZ[0.5]), 'cot0.2': (0, LZ[0.2]),
       'both.5.5': (LY[0.5], LZ[0.5]), 'both.5.2': (LY[0.5], LZ[0.2]), 'both.2.5': (LY[0.2], LZ[0.5])}
extra = {'F': {'out_switch': (1.05 * PRED['lam_y_star'], 0), 'cot_switch': (0, 1.05 * PRED['lam_z_star'])},
         'U': {f'out_cl{f}': (f * PRED['closure_ly_U'], 0) for f in [0.9, 1.1, 1.5]} | {f'cot_cl{f}': (0, f * PRED['closure_lz_U']) for f in [0.9, 1.1, 1.5]},
         'S': {}}
for regime, (ks, mu) in {'F': (0, np.inf), 'U': (0, MU), 'S': (4, np.inf)}.items():
    P = dict(pts) if regime != 'S' else {k: pts[k] for k in ['base', 'out0.5', 'out0.2']}
    P.update(extra[regime])
    for name, (ly, lz) in P.items():
        t0 = time.time()
        c = replace(BASE, ks=ks, mu=mu, ly=ly, lz=lz)
        W1, B, D, Q, pz, M = setup(c, eps=1e-3 if ks else 0.0)
        W10 = W1.copy(); A0 = np.concatenate([W1, D], axis=1)
        W1, B, D, t, gn = run_to_convergence(W1, B, D, c, M, W10)
        q = quick(W1, B, D, c, Q, pz)
        mons = full_monitors(W1, B, D, c, pz, A0)
        r = dict(ly=ly, lz=lz, t=t, gn=gn, quick=q, mon=mons, O=(D + B @ W1)[:, :2, :2])
        if name.startswith('out') and regime in 'FS' and '0.' in name:
            c10 = replace(c, theta_z=10.0); pz10 = np.array([C.cot_prototype(c10, Q[i]) for i in range(len(Q))])
            r['mon_thz10'] = full_monitors(W1, B, D, c10, pz10, A0)
        if regime == 'U' and name in pts:
            r['O_full'] = D + B @ W1
        res[f'{regime}:{name}'] = r
        print(f"{regime}:{name:12s} t={t:5.0f} gn={gn.max():.1e} H/H0={q['H'].mean():.4f} o_p={q['o_p'].mean():.4f} share={np.mean(q['cot_p']/np.maximum(q['o_p'],1e-12)):.4f} "
              f"rho_y={np.mean([m_['output']['rho'] for m_ in mons]):.4f} rho_z={np.mean([m_['cot']['rho'] for m_ in mons]):.4f} spare={np.sqrt(q['spare_F2']).max():.2e} offd={q['offdiag'].max():.1e} ({time.time()-t0:.0f}s)", flush=True)
# P1: output equivalence
for name in pts:
    OF = res[f'F:{name}']['O']; OU = res[f'U:{name}']['O']
    res[f'P1:{name}'] = float(np.max(np.linalg.norm(OU - OF, axis=(1, 2)) / np.linalg.norm(OF, axis=(1, 2))))
    print('P1', name, res[f'P1:{name}'])
for k in list(res):
    if isinstance(res[k], dict):
        res[k].pop('O_full', None)
save('fixed047.json', res)
