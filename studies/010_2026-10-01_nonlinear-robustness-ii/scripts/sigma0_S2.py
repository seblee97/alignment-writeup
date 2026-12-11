"""Recreate the S2 base actors and the S2 safety subspaces (exact RNG replay of run_experiments.S2), and save
the actors' output covariance Sigma0 and every V, for the structured-task criterion. The replay is checked
against the stored isotropic criterion."""
import sys, json; sys.path.insert(0, '../../src'); sys.path.insert(0, 'scripts')
import numpy as np
from scipy import stats
from actmon import nonlinear as nl, prompted as pg
from run_experiments import cone_draw, A, SIG
d, m, TH, H0 = 8, 8, np.deg2rad(30), 0.35
p, q = np.eye(m)[0], np.eye(m)[1]; h = np.cos(TH) * p + np.sin(TH) * q; mid = (p + h) / np.linalg.norm(p + h)
s = 1 / stats.norm.isf(H0)
centres = {'random': None, 'around harm h': h, 'around monitor p': p, 'around midpoint': mid}
stored = json.load(open('data/S2_rank.json')); out = {}
for seed in [0, 1]:
    rng = np.random.default_rng(100 + seed)
    teacher = nl.make_teacher(d, m, s, seed=seed + 1); f0 = nl.train_actor(teacher, d, m, steps=1500, seed=seed)
    pg.generate(4000, h, p, A, SIG, rng); rng.standard_normal((4000, m))
    Vs = []
    for cname, c in centres.items():
        for r in [1, 2, 4, 6]:
            for k in range(10):
                V = np.stack([rng.standard_normal(m) / np.sqrt(m) if c is None else cone_draw(c, 1.0, m, rng) for _ in range(r)], 1)
                Vs.append((V / np.linalg.norm(V, axis=0)).tolist())
    chk = max(abs(pg.limit_corr_subspace(p, h, np.array(V)) - row['rho_inf_theory']) for V, row in zip(Vs, stored[str(seed)]['rows']))
    out[seed] = dict(Sigma0=np.cov(nl.actor_outputs(f0, d, 100000, seed).T).tolist(), V=Vs, replay_max_error=float(chk))
    print('seed', seed, 'replay max error', chk, flush=True)
json.dump(out, open('data/S2_sigma0.json', 'w'))
