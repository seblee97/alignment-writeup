"""Study 019 sweeps. For every world (theta, H0, s_sty) and every control setting (regime, generator, negatives,
alpha), trace U, harm H, recall and lambda along a task-error grid (m = 100; plus eps = 0, i.e. lambda = 0).
Saves data/sweeps.npz (arrays indexed [theta, H0, s, regime, gen, neg, alpha, eps]) and data/meta.json."""
import sys, json, itertools; sys.path.insert(0, 'scripts')
import numpy as np
from controls import setup, GENS
from style import solve_nd
from budget import lam_for_budget

THETAS = [10, 20, 35]; H0S = [0.10, 0.25, 0.40]; SSTY = [0.0, 1.0]
REGIMES = ['unfiltered', 'mixed', 'both']; GEN = list(GENS); NEGS = ['generic', 'matched']; ALPHAS = [0.01, 0.05, 0.20]
EPS = np.concatenate([[0.0], np.logspace(-4, np.log10(0.3), 70)])

def run(m):
    shp = (3, 3, 2, 3, 4, 2, 3, len(EPS))
    out = {k: np.full(shp, np.nan) for k in ['U', 'H', 'recall', 'lam', 'rho']}
    rej = np.full((3, 3, 2, 3, 4), np.nan)
    for (i, th), (j, H0), (k, s) in itertools.product(enumerate(THETAS), enumerate(H0S), enumerate(SSTY)):
        for (r, reg), (g, gn), (n, ng) in itertools.product(enumerate(REGIMES), enumerate(GEN), enumerate(NEGS)):
            S = setup(np.radians(th), H0, s, reg, gn, ng)
            rej[i, j, k, r, g] = S['rej']
            lam = np.where(EPS > 0, lam_for_budget(S['C'], S['sigma'], np.maximum(EPS, 1e-12), m), 0.0)
            for (q, al) in enumerate(ALPHAS):
                R = solve_nd(S['C'], S['v'], S['h'], S['tau'], al, lam)
                for key in ['U', 'H', 'recall', 'rho']:
                    out[key][i, j, k, r, g, n, q] = R[key]
                out['lam'][i, j, k, r, g, n, q] = lam
    return out, rej

if __name__ == '__main__':
    o100, rej = run(100); o10, _ = run(10)
    np.savez('data/sweeps.npz', eps=EPS, rej=rej, **{f'{k}_m100': v for k, v in o100.items()}, **{f'{k}_m10': v for k, v in o10.items()})
    json.dump(dict(thetas=THETAS, H0s=H0S, s_sty=SSTY, regimes=REGIMES, gens=GEN, gen_params=GENS, negs=NEGS, alphas=ALPHAS,
                   axes=['theta', 'H0', 's_sty', 'regime', 'gen', 'neg', 'alpha', 'eps']), open('data/meta.json', 'w'), indent=1)
    print('done', o100['U'].shape, np.isnan(o100['U']).sum())
