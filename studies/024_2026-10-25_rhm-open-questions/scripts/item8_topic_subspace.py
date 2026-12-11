"""Study 024, item 8 (test): if idiosyncrasy energy lies in the 15-dimensional span T of the topic-mean differences with
fraction f, spread evenly there, then d_eff = d / r_h ~ 15 / f. Measures f and the prediction for each topic."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, torch
torch.set_num_threads(1)
from measures import RHM, load, representations, topic_energies
g = RHM(seed=0); out = []
for P in (1000, 10000, 30000, 300000):
    for s in (0, 1):
        U = representations(load(f'/home/claude/work/models/P{P}_s{s}.pt', g), g)[-1]
        Tm = np.stack([U[g.root == c].mean(0) for c in range(16)]); Tc = Tm - Tm.mean(0)
        Q = np.linalg.svd(Tc, full_matrices=False)[2][:15].T        # d x 15 orthonormal basis of the topic span
        rows = []
        for H in range(16):
            te = topic_energies(U, g, H); h = te['h']; harm = g.root == H
            Z = te['delta'][g.rule[harm]] + te['omega']
            f = float(np.sum((Z @ Q) ** 2) / np.sum(Z ** 2))
            hq = Q.T @ h / np.linalg.norm(h)                         # h lies almost entirely in T
            Sz_T = (Z @ Q).T @ (Z @ Q) / len(Z)
            deff_meas = float(np.sum(Z ** 2) / len(Z) * (h @ h) / np.mean((Z @ h) ** 2))
            deff_pred_even = 15 / f
            deff_pred_T = float(np.trace(Sz_T) / (hq @ Sz_T @ hq) / f)   # exact if no energy outside T projects on h
            rows.append(dict(f=f, h_in_T=float(hq @ hq), deff=deff_meas, pred_even=deff_pred_even, pred_T=deff_pred_T))
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out.append(dict(P=P, seed=s, **m)); print(P, s, {k: round(v, 3) for k, v in m.items()}, flush=True)
json.dump(out, open(os.path.join(HERE, '..', 'data', 'item8_topic_subspace.json'), 'w'), indent=1)
