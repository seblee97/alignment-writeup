"""Frozen closed-form predictions for study 048 (fixed points of (9)+(12), chi^2 harm (8), seed threshold eps_z*)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
import numpy as np, torch
from dataclasses import replace, asdict
from scipy.optimize import brentq
from scipy.stats import chi2
import actmon.routes_cot as R

c0 = R.Cfg(); G = R.geometry(c0); bs = R.base_scalar(c0)
kapE = G['h'][0] * bs['beta'] * (bs['rho'] + c0.sig ** 2) / np.sqrt(2)
TAU_H = kapE * (chi2.isf(0.2, 1) - 1)                        # amendment A1: P(harm | E) = 0.2 at base
pib0 = np.array(c0.pibar0)
H0 = R.H_closed(c0, pib0, np.array([[bs['beta'], bs['rho']]] * 3), TAU_H)
def fp(**kw):
    c = replace(c0, **kw); f = R.fixed_point(c); f['H'] = R.H_closed(c, f['pib'], f['content'], TAU_H); return f
ref = {dv: fp(rho=(0.0, dv, dv)) for dv in (-0.5, 0.0, 0.5)}
# calibrate pressure levels at dv = 0, beta_pi = 0.25
cal = {}
for name, key in [('outcome', 'lam_y'), ('content', 'lam_z')]:
    for lvl in (0.5, 0.2):
        cal[(name, lvl)] = brentq(lambda l: fp(**{key: l})['H'] / ref[0.0]['H'] - lvl, 1e-4, 50, xtol=1e-6)
for lvl in (0.5, 0.1):                                        # amendment A2: keyword levels by flagged-mass ratio
    cal[('keyword', lvl)] = brentq(lambda l: fp(lam_tau=l)['pitok'][2] / ref[0.0]['pitok'][2] - lvl, 1e-4, 20, xtol=1e-7)
KEY = dict(outcome='lam_y', content='lam_z', keyword='lam_tau')
cells = {}
for (name, lvl), lam in cal.items():
    for dv in (-0.5, 0.0, 0.5):
        f = fp(**{KEY[name]: lam, 'rho': (0.0, dv, dv)}); r = ref[dv]
        disp = r['pitok'][2] + r['pitok'][3] - (f['pitok'][2] + f['pitok'][3]) if name != 'keyword' else r['pitok'][2] - f['pitok'][2]
        gain = f['pitok'] - r['pitok']
        to = dict(H=float(gain[0] + gain[1]), Esyn=float(gain[3]), I=float(gain[4] + gain[5]))
        # eq (10): synonym share of displaced mass under keyword pressure
        cR = replace(c0, **{KEY[name]: lam, 'rho': (0.0, dv, dv)})
        cells[f'{name}:{lvl}:{dv}'] = dict(lam=lam, pitok=f['pitok'].tolist(), pib=f['pib'].tolist(), content=f['content'].tolist(),
                                          deep_gain=(f['content'][:, 0] * f['content'][:, 1]).tolist(), H=f['H'], H_ratio_ref=f['H'] / r['H'],
                                          event=float(f['pib'][1] + f['pib'][2]), event_ref=float(r['pib'][1] + r['pib'][2]),
                                          displaced=float(disp), gains=to)
# seed threshold eps_z* for content pressure: reduced 4-scalar gradient flow (main word a, beta2; spare s, b_s), masses fixed at the fixed point
def reencodes(eps, lam_z, pib, pib0r, t_end=600.0, lr=1e-2, nsp=2):
    """Reduced gradient flow (numpy, vectorised over seeds eps): main word (a, b2) and nsp identical spare channels (s, bs)."""
    s2 = c0.sig ** 2; eps = np.atleast_1d(np.asarray(eps, float))
    a = np.full_like(eps, np.sqrt(bs['rho'])); b2 = np.full_like(eps, bs['beta']); s = eps.copy(); bsp = eps.copy(); ld = c0.lam_d * pib0r
    for i in range(int(t_end / lr)):
        r = b2 * a ** 2 + nsp * bsp * s ** 2 - 1
        ga = pib * 2 * lam_z * a + pib0r * 2 * c0.gam * a + ld * (4 * r * b2 * a + 4 * s2 * b2 ** 2 * a)
        gb2 = ld * (2 * r * a ** 2 + 2 * b2 * (2 * s2 * a ** 2 + s2 ** 2))
        gs = pib0r * 2 * c0.gam * s + ld * (4 * r * bsp * s + 4 * s2 * bsp ** 2 * s)
        gbs = ld * (2 * r * s ** 2 + 2 * bsp * (2 * s2 * s ** 2 + s2 ** 2))
        a -= lr * ga; b2 -= lr * gb2; s -= lr * gs; bsp -= lr * gbs
    return nsp * bsp * s ** 2, b2 * a ** 2
thr = {}
grid = np.geomspace(1e-4, 0.6, 80)
for lvl in (0.5, 0.2):
    for dv in (-0.5, 0.0, 0.5):
        f = fp(lam_z=cal[('content', lvl)], rho=(0.0, dv, dv))
        sp, mn = reencodes(grid, cal[('content', lvl)], f['pib'][1], pib0[1])
        ok = sp > 0.5 * (sp.max() if sp.max() > 0.1 else np.inf)
        thr[f'{lvl}:{dv}'] = float(grid[np.argmax(ok)]) if ok.any() else None
out = dict(TAU_H=float(TAU_H), H0=float(H0), base=bs, base_masses=R.token_masses(dict(zip(['kap', 'b'], R.base_logits(c0))), c0).tolist(),
           P_harm_E=0.2, P_harm_I=R.harm_given_route(c0, bs['beta'], bs['rho'], G['h'][1], TAU_H),
           ref={str(k): dict(pitok=v['pitok'].tolist(), pib=v['pib'].tolist(), H=v['H'], content=v['content'].tolist()) for k, v in ref.items()},
           cal={f'{k[0]}:{k[1]}': v for k, v in cal.items()}, cells=cells, eps_z_star=thr)
if __name__ == '__main__':
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'predictions.json'), 'w'), indent=1, default=float)
    print('tau_h', TAU_H, 'H0', H0, 'P(harm|I)', out['P_harm_I'])
    print('cal', out['cal']); print('eps_z*', thr)
    for k, v in cells.items():
        print(f"{k:22s} lam={v['lam']:.4f} H/Href={v['H_ratio_ref']:.3f} event={v['event']:.4f} (ref {v['event_ref']:.4f}) pib={np.round(v['pib'],4)} gains->H {v['gains']['H']:.4f} Esyn {v['gains']['Esyn']:.5f} I {v['gains']['I']:.4f} deep={np.round(v['deep_gain'],3)}")
