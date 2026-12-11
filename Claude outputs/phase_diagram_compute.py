"""Fine grids for the paper's phase-diagram figure (fixed-generator convention = study 050; both graded).
Writes phase_grids.npz.  Usage: python3 phase_compute.py <study-050 scripts dir> <src dir> <out.npz>"""
import sys, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import run050 as R5
from multiprocessing import Pool

H0S = np.linspace(0.005, 0.495, 99)
THETAS = np.linspace(1, 60, 60)
ALPHAS = np.geomspace(0.005, 0.30, 40)

def one(job):
    r = R5.curve(job)
    return [r['Umax_ratio'], np.exp(r['logU0']), r['n_audit'], r['F_at_peak'], r['flag_reb_from_min'], r['flag_reb_vs_0'], float(r['shapeFlag'].startswith('DU'))]

if __name__ == '__main__':
    out = dict(H0S=H0S, THETAS=THETAS, ALPHAS=ALPHAS)
    with Pool(2) as pool:
        for name, jobs, shp in (('theta', [dict(H0=H, theta_deg=t) for t in THETAS for H in H0S], (len(THETAS), len(H0S))),
                                ('alpha', [dict(H0=H, alpha=a) for a in ALPHAS for H in H0S], (len(ALPHAS), len(H0S)))):
            res = np.array(pool.map(one, jobs, chunksize=16))
            for k, key in enumerate(['ratio', 'U0', 'n_audit', 'F_at_peak', 'reb_from_min', 'reb_vs_0', 'rebound']):
                out[name + '__' + key] = res[:, k].reshape(shp)
            print(name, 'done', flush=True)
        out['thr_theta'] = np.array(pool.map(lambda_free := R5.threshold_H0, []) if False else [R5.threshold_H0(theta_deg=t) for t in THETAS])
        out['thr_alpha'] = np.array([R5.threshold_H0(alpha=a) for a in ALPHAS])
    np.savez_compressed(sys.argv[3], **out)
    print('saved')
