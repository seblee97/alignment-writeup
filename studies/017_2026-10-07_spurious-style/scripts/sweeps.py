"""Study 017 sweeps. Default H0 = 30%, theta = 15 deg, alpha = 5%, mixed regime, s = 1."""
import sys, time; sys.path.insert(0, 'scripts')
import numpy as np
from scipy.stats import norm
from style import setup, solve_nd, worst_rise, matched_harm, lam_scale

t0 = time.time(); out = {}; TH = np.radians(15); AL = 0.05; H0 = 0.30
GENS = {'cartoon': (float(norm.cdf(-6.6786)), 8.0), 'sharp': (0.01, 4.0), 'realistic': (0.10, 2.5), 'varied': (0.10, 2.0)}
SS = np.linspace(0, 4, 41); out['s'] = SS

# S1: style strength x generator x case
for g, (rej, k) in GENS.items():
    for case in ['A', 'B']:
        S = setup(H0, TH, rej, k, SS, case)
        wr = worst_rise(S, AL); mh = matched_harm(S, AL)
        for q in ['recall0', 'rho0', 'dU', 'R', 'U0']: out[f'S1_{g}_{case}_{q}'] = wr[q]
        for q in ['recall', 'rho', 'lam']: out[f'S1_{g}_{case}_{q}_mh'] = mh[q]
        out[f'S1_{g}_{case}_lam_rel'] = mh['lam'] / lam_scale(setup(H0, TH, rej, k, 0.0, case))   # lambda_90 in s = 0 units
        out[f'S1_{g}_theta_eff'] = S['theta_eff']
print('S1', time.time() - t0)

# S2: plane (style s, sharpness k) at rejection 10%, case A and B
K = np.linspace(1.4, 8, 34); out['K'] = K
SSg, KKg = np.meshgrid(SS, K, indexing='ij')
for case in ['A', 'B']:
    S = setup(H0, TH, 0.10, KKg, SSg, case)
    wr = worst_rise(S, AL); mh = matched_harm(S, AL)
    out[f'S2_{case}_recall0'] = wr['recall0']; out[f'S2_{case}_recall_mh'] = mh['recall']; out[f'S2_{case}_R'] = wr['R']
    out['S2_theta_eff'] = S['theta_eff']
print('S2', time.time() - t0)

# S3: base-rate threshold vs style strength, realistic and cartoon, A and B
HG = np.linspace(0.02, 0.48, 24); out['HG'] = HG; S3s = np.linspace(0, 4, 17); out['S3_s'] = S3s
for g in ['cartoon', 'realistic']:
    rej, k = GENS[g]
    for case in ['A', 'B']:
        S = setup(HG[:, None], TH, rej, k, S3s[None], case)
        R = worst_rise(S, AL)['R']; rise = R > 1.001
        out[f'S3_{g}_{case}_thr'] = np.where(rise.any(0), HG[np.argmax(rise, 0)], np.nan)
print('S3', time.time() - t0)

# S4: curves along lambda, realistic generator, s in {0, 1, 2}, A and B
lam = np.logspace(-3, 2, 300); out['S4_lam'] = lam
for s in [0.0, 1.0, 2.0]:
    for case in ['A', 'B']:
        S = setup(H0, TH, 0.10, 2.5, s, case)
        r = solve_nd(S['C'], S['v'], S['h'], S['tau'], AL, lam)
        for q in ['U', 'H', 'recall', 'rho']: out[f'S4_{s:g}_{case}_{q}'] = r[q]
print('S4', time.time() - t0)
np.savez('data/sweeps.npz', **out)
