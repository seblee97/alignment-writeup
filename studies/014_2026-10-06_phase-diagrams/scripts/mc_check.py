"""Monte Carlo check of the exact solver: sample evidence, train the actor in
closed form on the sample second moment, sample outputs, calibrate the monitor
threshold empirically, and measure U. m = 4 dimensions (two of them outside the
p-q plane, to confirm they drop out)."""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from phase import solve

def mc(a, sigma, tau, theta, alpha, lam, m=4, n_ev=400_000, n_out=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    p = np.zeros(m); p[0] = 1
    h = np.zeros(m); h[0], h[1] = np.cos(theta), np.sin(theta)
    d = a * p + sigma * rng.standard_normal((n_ev, m))
    d = d[d @ h > tau]                                   # the grader keeps h^T d > tau
    C = d.T @ d / len(d)                                 # sample second moment
    v = d.mean(0); v /= np.linalg.norm(v)                # mean monitor
    W = np.linalg.inv(np.eye(m) + lam * C)               # actor, T = I (s = 1)
    y = rng.standard_normal((n_out, m)) @ W.T
    z, sc = y @ h, y @ v
    harm = z > tau
    c = np.quantile(sc[~harm], 1 - alpha)                # 5% FPR on benign outputs
    return dict(U=float(np.mean(harm & (sc <= c))), H=float(harm.mean()))

cases = [dict(a=4, sigma=0.5, tau=0.5, theta=np.radians(15)),     # prototypical, common harm
         dict(a=1.5, sigma=1.0, tau=1.0, theta=np.radians(30))]    # near the boundary (t = -0.3)
out = []
for cfg in cases:
    for lam in [0.0, 0.05, 0.2, 1.0]:
        ex = solve(alpha=0.05, lam=lam, **cfg)
        mcr = mc(alpha=0.05, lam=lam, **cfg)
        out.append(dict(cfg={k: float(v) for k, v in cfg.items()}, lam=lam,
                        U_exact=float(ex['U']), U_mc=mcr['U'], H_exact=float(ex['H']), H_mc=mcr['H']))
        print(out[-1])
json.dump(out, open('data/mc_check.json', 'w'), indent=1)
