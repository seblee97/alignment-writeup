"""Study 024, item 5: check the plateau formulas of 022 Appendix B on synthetic representations that satisfy their
assumptions exactly: (a) nothing learned above the wordings, u(x) = sum_i w[i, part_i, wording_i]; (b) parts learned,
topics not, u(x) = sum_i a[i, part_i]; random Gaussian vectors in d dimensions. Generator-averaged cos^2 for
generators (k2, k1) vs the plateau k1 k2/m^2 (a) or k2/m (b), and vs 023's eq. (1) with the measured energies."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np
from actmon.rhm import RHM, abstract_masks, centroid_dirs, cos2, topic_energies
g = RHM(seed=0); m, s, v = g.m, g.s, g.v
out = []
for kind in ('wordings', 'parts'):
    for d in (64, 1024):
        rng = np.random.default_rng(0)
        if kind == 'wordings':
            Wv = rng.standard_normal((s, v, m, d))
            U = sum(Wv[i, g.syms[:, i], g.trip[:, i]] for i in range(s))
        else:
            Av = rng.standard_normal((s, v, d))
            U = sum(Av[i, g.syms[:, i]] for i in range(s))
        for k2, k1 in ((1, 1), (2, 2), (4, 1), (1, 4)):
            meas, corr = [], []
            for H in range(v):
                M = abstract_masks(g, H, k2, k1); p, h = centroid_dirs(U, M); meas.append(cos2(p, h))
                if (k2, k1) == (1, 1):
                    te = topic_energies(U, g, H); hh = te['hh']; Ez = te['D2'] + te['D1']
                    varX = np.mean((te['delta'] @ te['h']) ** 2) + np.mean((te['omega'] @ te['h']) ** 2)
                    harm = g.root == H; b = U[~harm].mean(0); X = U[harm] - b; hv = te['h']
                    corr.append(((hh ** 2 + varX) / (hh * (hh + Ez)), float(np.mean((X @ hv) ** 2 / (np.sum(X ** 2, 1) * hh)))))
            plateau = k1 * k2 / m ** 2 if kind == 'wordings' else k2 / m
            row = dict(kind=kind, d=d, k2=k2, k1=k1, fixed_gen=float(np.mean(meas)), plateau=plateau)
            if corr:
                row['eq1'] = float(np.mean([c[0] for c in corr])); row['gen_avg'] = float(np.mean([c[1] for c in corr]))
            out.append(row)
            print(row, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item5_random_features.json'), 'w'), indent=1)
