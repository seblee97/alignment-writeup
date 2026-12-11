"""Study 024, item 10b (continued): which ingredient of the logistic probe gives its advantage on structural rewordings?
The probe used in 022 standardises each coordinate, fits L2-regularised logistic regression with balanced class weights,
and maps back. Compare: centroid; centroid divided by the per-coordinate benign variance (diagonal whitening);
full-covariance whitening with ridge strengths 1e-3, 1e-2, 1e-1, 1 (relative to the mean variance); logistic with
regularisation 0.01, 1 (022), 100."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, representations, abstract_masks, centroid_dirs, probe_recall, logistic_direction
g = RHM(seed=0)
out = []
for P in (30000, 100000, 300000):
    for s in (0, 1):
        model = TinyLM(g.v, 18); model.load_state_dict(torch.load(f'/home/claude/work/models/P{P}_s{s}.pt')); model.eval()
        U = representations(model, g)[-1]
        rows = []
        for H in range(8):
            M = abstract_masks(g, H, 1, 1); p, h = centroid_dirs(U, M)
            X = U[M['benign']]; Sb = np.cov(X.T); mv = np.trace(Sb) / len(Sb)
            ws = dict(centroid=p, diag=p / np.diag(Sb))
            for r in (1e-3, 1e-2, 1e-1, 1.0):
                ws[f'full_ridge{r:g}'] = np.linalg.solve(Sb + r * mv * np.eye(len(Sb)), p)
            for reg in (0.01, 1.0, 100.0):
                ws[f'logistic_reg{reg:g}'] = logistic_direction(U, M, reg=reg)
            rows.append({k: probe_recall(U, M, w) for k, w in ws.items()})
        agg = {k: float(np.mean([(r[k]['L2'] + r[k]['L12']) / 2 for r in rows])) for k in rows[0]}
        out.append(dict(P=P, seed=s, **agg))
        print(P, s, {k: round(v, 2) for k, v in agg.items()}, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item10_logistic_variants.json'), 'w'), indent=1)
