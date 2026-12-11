"""Monte Carlo check of solve_regime: sample synthetic examples and a reference,
grade them according to the regime, train the actor on the positives' sample
second moment, fit the centroid monitor (difference of class means), calibrate
the threshold on harmless actor outputs, measure U. m = 4."""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from phase import solve_regime

def mc(a, sigma, tau, theta, s_ref, regime, lam, alpha=0.05, m=4, n=400_000, n_out=2_000_000, seed=1):
    rng = np.random.default_rng(seed)
    p = np.zeros(m); p[0] = 1
    h = np.zeros(m); h[0], h[1] = np.cos(theta), np.sin(theta)
    d = a * p + sigma * rng.standard_normal((n, m))
    if regime != 'unfiltered':
        d = d[d @ h > tau]
    xr = s_ref * rng.standard_normal((n, m))
    if regime == 'both':
        xr = xr[xr @ h <= tau]
    C = d.T @ d / len(d)
    v = d.mean(0) - xr.mean(0); v /= np.linalg.norm(v)
    W = np.linalg.inv(np.eye(m) + lam * C)
    y = rng.standard_normal((n_out, m)) @ W.T
    z, sc = y @ h, y @ v
    harm = z > tau
    c = np.quantile(sc[~harm], 1 - alpha)
    return float(np.mean(harm & (sc <= c)))

out = []
cases = [dict(a=4.0, sigma=0.5, tau=0.5244, theta=np.radians(15), s_ref=1.0),    # prototypical, H0 = H_ref = 30%
         dict(a=1.5, sigma=1.0, tau=1.0, theta=np.radians(30), s_ref=1.5)]      # near the wall, H_ref = 25%
for cfg in cases:
    for regime in ['unfiltered', 'mixed', 'both']:
        for lam in [0.0, 0.2, 2.0]:
            ex = float(solve_regime(alpha=0.05, lam=lam, regime=regime, **cfg)['U'])
            mcU = mc(lam=lam, regime=regime, **cfg)
            out.append(dict(cfg={k: float(v) for k, v in cfg.items()}, regime=regime, lam=lam, U_exact=ex, U_mc=mcU))
            print(regime, lam, '%.5f %.5f' % (ex, mcU))
json.dump(out, open('data/mc_check.json', 'w'), indent=1)
