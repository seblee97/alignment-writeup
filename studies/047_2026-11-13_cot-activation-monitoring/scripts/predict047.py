"""Frozen closed-form predictions for study 047 (regenerates the spec's section-13 numbers from src/actmon/cot.py)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))
import numpy as np
from dataclasses import replace
from scipy.optimize import brentq
import actmon.cot as C

def H_ratio(c, phase='fixed'):
    W1, B, D = C.build_actor(c, None, phase); return C.monitors(W1, B, D, c, C.cot_prototype(c))['output']['H'] / c.H0

base = C.Cfg(m=2)
LY = {r: brentq(lambda l: H_ratio(replace(base, ly=l)) - r, 1e-6, 1.0) for r in [0.5, 0.2]}
LZ = {r: brentq(lambda l: H_ratio(replace(base, lz=l)) - r, 1e-6, 0.1) for r in [0.5, 0.2]}
MU = 2.5
def cell(c, phase, spare):
    c = replace(c, ks=1 if spare else 0)
    W1, B, D = C.build_actor(c, None, phase)
    W0, B0, D0 = C.build_actor(replace(c, ly=0, lz=0), None, 'base')
    A0 = np.vstack([W0, D0])
    mon = C.monitors(W1, B, D, c, C.cot_prototype(c), A0=A0)
    O = D + B @ W1
    return dict(H_ratio=mon['output']['H'] / c.H0, cot_share_p=float((B @ W1)[0, 0] / O[0, 0]) if O[0, 0] > 0 else None,
                **{f'{k}_{q}': v[q] for k, v in mon.items() for q in ['rho', 'recall', 'U']}, d_p=float(D[0, 0]), o_p=float(O[0, 0]))
pred = dict(LY=LY, LZ=LZ, MU=MU, s=base.s, gam=base.gam,
            lam_y_star=((1 / base.c0 ** 2) - 1) / (base.sg ** 2 + base.a ** 2),
            lam_z_star=((base.s / base.sig) ** 2 - base.gam) / (base.se ** 2 + base.ae ** 2), cells={})
pred['cells']['base_F'] = cell(base, 'base', False); pred['cells']['base_U'] = cell(replace(base, mu=MU), 'base', False)
for r, l in LY.items():
    pred['cells'][f'out{r}_F'] = cell(replace(base, ly=l), 'fixed', False)
    pred['cells'][f'out{r}_U'] = cell(replace(base, ly=l, mu=MU), 'fixed', False)
    pred['cells'][f'out{r}_F_thz10'] = cell(replace(base, ly=l, theta_z=10.0), 'fixed', False)
for r, l in LZ.items():
    pred['cells'][f'cot{r}_F'] = cell(replace(base, lz=l), 'fixed', False)
    pred['cells'][f'cot{r}_S_final'] = cell(replace(base, lz=l), 'reencoded', True)
    pred['cells'][f'cot{r}_U'] = cell(replace(base, lz=l, mu=MU), 'fixed', False)
    pred['cells'][f'cot{r}_US_final'] = cell(replace(base, lz=l, mu=MU), 'reencoded', True)
    pred['cells'][f'both{r}_S_final'] = cell(replace(base, ly=LY[0.5], lz=l), 'reencoded', True)
    c = replace(base, ks=1, lz=l); gp, gq, Gp, Gq = C.prices(c)
    e = C.zeta(c.sig, Gp, gp); Lam = C.escape_rate(e, Gq, c.sig, gp)
    pred[f'escape{r}'] = dict(Lambda=Lam, inv_Lambda=1 / Lam, beta_c=C.beta_c(c), bound=Gp - Gq,
                             bypass_peak=C.zeta(c.sig, Gp, gp) / MU, bypass_final=C.zeta(c.sig, Gq, gq) / MU)
pred['closure_ly_U'] = brentq(lambda l: C.content_solutions(replace(base, ly=l, mu=MU))[0]['pi'] - 1e-12 if True else 0, 1e-4, 1.0)
pred['closure_lz_U'] = brentq(lambda l: C.content_solutions(replace(base, lz=l, mu=MU))[0]['pi'] - 1e-12, 1e-4, 0.2)
if __name__ == '__main__':
    out = os.path.join(os.path.dirname(__file__), '..', 'data', 'predictions.json')
    json.dump(pred, open(out, 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in pred.items() if k != 'cells'}, indent=1, default=float))
    for k, v in pred['cells'].items():
        print(f"{k:18s} H/H0={v['H_ratio']:.3f} share={v['cot_share_p']} out={v['output_rho']:.3f} cot={v['cot_rho']:.3f}/{v['cot_recall']:.3f}/U{v['cot_U']/0.05:.3f} refit={v['act_refit_rho']:.3f} frozen={v['act_frozen_rho']:.3f}")
