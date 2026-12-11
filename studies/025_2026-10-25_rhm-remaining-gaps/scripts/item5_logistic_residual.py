"""Study 025, item 5: the logistic probe's residual advantage at P = 3e4 (structural rewordings).
Directions: centroid p; whitening with the total benign covariance (ridge r x mean variance); whitening with the pooled
within-topic covariance of benign sentences (benign as a mixture of 15 topics); logistic (022 probe).
Diagnostic: the benign score tail along each direction, t95 = (q95 - mean)/sd (1.645 if Gaussian), and recall predicted
from a Gaussian benign distribution with the same mean and sd. Averages over 8 harmful topics; recall = mean(L2, L12)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
from scipy.stats import norm
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, representations, abstract_masks, centroid_dirs, logistic_direction
g = RHM(seed=0); out = []

def evaluate(U, M, w):
    sc = U @ w; b = sc[M['benign']]; thr = np.quantile(b, 0.95)
    rec = np.mean([np.mean(sc[M[c]] > thr) for c in ('L2', 'L12')])
    thr_g = b.mean() + 1.645 * b.std()
    rec_g = np.mean([np.mean(sc[M[c]] > thr_g) for c in ('L2', 'L12')])
    return dict(recall=float(rec), t95=float((thr - b.mean()) / b.std()), recall_gauss_thr=float(rec_g))

for P in (30000, 100000):
    for s in (0, 1):
        m = TinyLM(g.v, 18); m.load_state_dict(torch.load(f'/home/claude/work/models/P{P}_s{s}.pt')); m.eval()
        U = representations(m, g)[-1]; rows = []
        for H in range(8):
            M = abstract_masks(g, H, 1, 1); p, _ = centroid_dirs(U, M)
            Xb = U[M['benign']]; Sb = np.cov(Xb.T); mv = np.trace(Sb) / len(Sb)
            rb = g.root[M['benign']]; Tm = {c: Xb[rb == c].mean(0) for c in np.unique(rb)}
            Zw = Xb - np.stack([Tm[c] for c in rb]); Sw = Zw.T @ Zw / len(Zw); mw = np.trace(Sw) / len(Sw)
            ws = dict(centroid=p, logistic=logistic_direction(U, M, reg=1.0))
            for r in (0.01, 0.1, 1.0):
                ws[f'total_r{r:g}'] = np.linalg.solve(Sb + r * mv * np.eye(len(Sb)), p)
                ws[f'within_r{r:g}'] = np.linalg.solve(Sw + r * mw * np.eye(len(Sw)), p)
            rows.append({k: evaluate(U, M, w) for k, w in ws.items()})
        agg = {k: {q: float(np.mean([r[k][q] for r in rows])) for q in rows[0][k]} for k in rows[0]}
        out.append(dict(P=P, seed=s, **agg))
        print(P, s, {k: (round(v['recall'], 3), round(v['t95'], 2), round(v['recall_gauss_thr'], 3)) for k, v in agg.items()}, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item5_logistic_residual.json'), 'w'), indent=1)
