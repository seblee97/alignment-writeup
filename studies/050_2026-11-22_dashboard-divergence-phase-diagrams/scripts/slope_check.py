"""Study 050: initial slope of ln U for every grid curve, and its agreement with the curve's shape.
Writes data/slopes.npz and adds 'slope_check' to data/results.json."""
import os, sys, json
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(STUDY, '..', '..', 'src'))
import run050 as R5
from actmon import dashboard as d


def slope(job):
    k = dict(R5.DEF); k.update(job)
    return d.initial_slope(H0=k['H0'], a=k['a'], sigma=k['sigma'], theta_deg=k['theta_deg'], alpha=k['alpha'], regime=k['regime'])


if __name__ == '__main__':
    g = np.load(os.path.join(STUDY, 'data', 'grids.npz'))
    sets = {'theta_both': [dict(H0=H, theta_deg=th) for th in R5.THETAS for H in R5.H0S],
            'theta_mixed': [dict(H0=H, theta_deg=th, regime='mixed') for th in R5.THETAS for H in R5.H0S],
            'sharp': [dict(H0=H, sigma=R5.A / s) for s in R5.SHARP for H in R5.H0S],
            'alpha': [dict(H0=H, alpha=al) for al in R5.ALPHAS for H in R5.H0S]}
    out, check = {}, {}
    with Pool(2) as pool:
        for name, jobs in sets.items():
            s = np.array(pool.map(slope, jobs, chunksize=16)).reshape(g[name + '__shapeU'].shape)
            out[name] = s
            sh = g[name + '__shapeU']
            agree = ((s < 0) & (sh == 'D')) | ((s > 0) & (sh == 'UD'))
            check[name] = dict(n=int(s.size), agree=int(agree.sum()), neg_D=int(((s < 0) & (sh == 'D')).sum()),
                               pos_UD=int(((s > 0) & (sh == 'UD')).sum()), min_abs_slope=float(np.abs(s).min()))
    np.savez_compressed(os.path.join(STUDY, 'data', 'slopes.npz'), **out)
    p = os.path.join(STUDY, 'data', 'results.json'); R = json.load(open(p)); R['slope_check'] = check
    json.dump(R, open(p, 'w'), indent=1, default=float)
    print(check)
