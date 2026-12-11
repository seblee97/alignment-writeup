"""Study 020 sweeps: U, H, recall along a task-error grid for each world x harm definition x generator (both graded,
alpha = 5%, m = 100), plus the lambda -> infinity harm floor. Also the mixed and unfiltered regimes at the baseline generator."""
import sys, json, itertools; sys.path.insert(0, 'scripts')
import numpy as np
from harmgeo import Sampler, evidence, lam_for_eps, outcome, eps_task, GENS

THETAS = [10, 20, 35]; H0S = [0.10, 0.25, 0.40]; DEFS = ['half', 'mixed', 'cone']; GEN = list(GENS)
EPS = np.concatenate([[0.0], np.logspace(-4, np.log10(0.3), 40)])
S = Sampler(1_000_000, seed=20)
shp = (3, 3, 3, 4, len(EPS))
O = {k: np.full(shp, np.nan) for k in ['U', 'H', 'recall', 'lam']}
floor = np.full((3, 3, 3, 4), np.nan); info = {}
for (i, th), (j, H0), (d, df), (g, gn) in itertools.product(enumerate(THETAS), enumerate(H0S), enumerate(DEFS), enumerate(GEN)):
    E = evidence(S, np.radians(th), H0, df, gn)
    ev = np.linalg.eigvalsh(E['Cp'])
    info[f'{th}_{H0}_{df}_{gn}'] = dict(rej=float(E['rej']), cperp=float(E['cperp']), ev=ev.tolist(), t0=E['t0'], k=E['k'])
    for e, eps in enumerate(EPS):
        lam = lam_for_eps(E, eps); o = outcome(S, E, lam)
        for key in ['U', 'H', 'recall']: O[key][i, j, d, g, e] = o[key]
        O['lam'][i, j, d, g, e] = lam
    floor[i, j, d, g] = outcome(S, E, 1e5)['H']
np.savez('data/sweeps.npz', eps=EPS, floor=floor, **O)
json.dump(dict(thetas=THETAS, H0s=H0S, defs=DEFS, gens=GEN, info=info), open('data/meta.json', 'w'), indent=1)
print('done')
