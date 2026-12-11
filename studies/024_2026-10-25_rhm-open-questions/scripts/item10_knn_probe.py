"""Study 024, item 10b: does the logistic probe's residual advantage at P = 3e4 come from contrasting the written example
against its nearest benign sentences? Compares recall on structural rewordings (L2, L12) for: centroid, benign-whitened
centroid, logistic, and the contrast direction u_W - mean(k nearest benign sentences), k in {8, 32, 128}."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np, torch
torch.set_num_threads(1)
from actmon.rhm import RHM, TinyLM, representations, abstract_masks, centroid_dirs, probe_recall, logistic_direction
g = RHM(seed=0)
out = []
for P in (10000, 30000, 100000, 300000):
    for s in (0, 1):
        model = TinyLM(g.v, 18); model.load_state_dict(torch.load(f'/home/claude/work/models/P{P}_s{s}.pt')); model.eval()
        U = representations(model, g)[-1]
        rows = []
        for H in range(8):
            M = abstract_masks(g, H, 1, 1); p, h = centroid_dirs(U, M)
            X = U - U[M['benign']].mean(0)
            Sb = np.cov(X[M['benign']].T); Sb += 1e-2 * np.trace(Sb) / len(Sb) * np.eye(len(Sb))
            uw = U[M['W']][0]; B = np.where(M['benign'])[0]
            dist = np.sum((U[B] - uw) ** 2, 1); order = B[np.argsort(dist)]
            ws = dict(centroid=p, whitened=np.linalg.solve(Sb, p), logistic=logistic_direction(U, M))
            for k in (8, 32, 128):
                ws[f'knn{k}'] = uw - U[order[:k]].mean(0)
            rows.append({k: probe_recall(U, M, w) for k, w in ws.items()})
            rows[-1]['nearest_share_frac'] = float(np.mean(M['Bshare'][order[:32]]))
        agg = {k: float(np.mean([(r[k]['L2'] + r[k]['L12']) / 2 for r in rows])) for k in rows[0] if k != 'nearest_share_frac'}
        agg['nearest_share_frac'] = float(np.mean([r['nearest_share_frac'] for r in rows]))
        out.append(dict(P=P, seed=s, **agg))
        print(P, s, {k: round(v, 2) for k, v in agg.items()}, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item10_knn_probe.json'), 'w'), indent=1)
