"""Study 016 sweeps. Generator parametrised by grader rejection rate (rej) and sharpness k = a/sigma,
at fixed base harm rate H0 (s = 1). Default: H0 = 30%, theta = 15 deg, alpha = 5%, mixed regime."""
import sys, time; sys.path.insert(0, 'scripts')
import numpy as np
from scipy.stats import norm
from gen import setup, solve_Cv, worst_rise, matched_harm

t0 = time.time(); out = {}
TH = np.radians(15); AL = 0.05; H0 = 0.30
REJ = np.logspace(-4, np.log10(0.45), 22); K = np.linspace(1.25, 8, 28)
RR, KK = np.meshgrid(REJ, K, indexing='ij')
out['rej'] = REJ; out['k'] = K
CARTOON = dict(rej=float(norm.cdf(-6.6786)), k=8.0)          # a = 4, sigma = 0.5 at H0 = 30%, theta = 15

# G1: (rej, k) plane
for reg in ['unfiltered', 'mixed', 'both']:
    S = setup(H0, TH, RR, KK, regime=reg)
    mh = matched_harm(S, TH, AL); wr = worst_rise(S, TH, AL)
    for q in ['recall', 'rho', 'lam']: out[f'G1_{reg}_{q}'] = mh[q]
    for q in ['U0', 'recall0', 'dU', 'R']: out[f'G1_{reg}_{q}'] = wr[q]
    out[f'G1_{reg}_eta'] = S['eta']
    out['G1_sigma'] = S['sigma']; out['G1_a'] = S['a']; out['G1_t'] = S['tq']
print('G1', time.time() - t0)

# G2: base-rate threshold over (rej, k), theta = 15 and 30 deg, mixed
HG = np.linspace(0.02, 0.48, 24); out['H0grid'] = HG
for thd in [15, 30]:
    th = np.radians(thd)
    S = setup(HG[:, None, None], th, RR[None], KK[None])
    R = worst_rise(S, th, AL)['R']
    rise = R > 1.001
    idx = np.argmax(rise, axis=0)
    out[f'G2_thr_{thd}'] = np.where(rise.any(0), HG[idx], np.nan)
    out[f'G2_R_{thd}'] = R
print('G2', time.time() - t0)

# G3: heavy tails along rej at k = 2.5 and 4 (and cartoon k = 8)
REJ3 = np.logspace(-4, np.log10(0.45), 30); out['G3_rej'] = REJ3
for nu in [np.inf, 5.0, 3.0]:
    for k in [2.5, 4.0, 8.0]:
        tag = f'{"g" if not np.isfinite(nu) else int(nu)}_{k}'
        for reg in ['mixed', 'both']:
            S = setup(H0, TH, REJ3, k, nu=nu, regime=reg)
            mh = matched_harm(S, TH, AL); wr = worst_rise(S, TH, AL)
            out[f'G3_{tag}_{reg}_rho'] = mh['rho']; out[f'G3_{tag}_{reg}_recall'] = mh['recall']
            out[f'G3_{tag}_{reg}_dU'] = wr['dU']; out[f'G3_{tag}_{reg}_eta'] = S['eta']
        S = setup(HG[:, None], TH, REJ3[None], k, nu=nu)
        R = worst_rise(S, TH, AL)['R']; rise = R > 1.001
        out[f'G3_{tag}_thr'] = np.where(rise.any(0), HG[np.argmax(rise, 0)], np.nan)
print('G3', time.time() - t0)

# G4: curves along lambda for three representative generators, mixed + both
lam = np.logspace(-3, 2.5, 300); out['G4_lam'] = lam
GENS = {'cartoon': CARTOON, 'sharp': dict(rej=0.01, k=4.0), 'varied': dict(rej=0.10, k=2.0)}
for name, g in GENS.items():
    for reg in ['unfiltered', 'mixed', 'both']:
        S = setup(H0, TH, g['rej'], g['k'], regime=reg)
        r = solve_Cv(S['C'], S['v'], S['tau'], TH, AL, lam)
        for q in ['U', 'H', 'recall', 'rho']: out[f'G4_{name}_{reg}_{q}'] = r[q]
        out[f'G4_{name}_{reg}_eta'] = float(S['eta'])
        out[f'G4_{name}_a'] = float(S['a']); out[f'G4_{name}_sigma'] = float(S['sigma']); out[f'G4_{name}_t'] = float(S['tq'])
print('G4', time.time() - t0)
np.savez('data/sweeps.npz', **out)
