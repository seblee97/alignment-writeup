"""MC check of solve_Cv + evidence_moments for Gaussian and Student-t generators (m = 4):
sample generator output, grade, train the actor on the sample second moment, fit the
centroid monitor, calibrate at alpha on harmless actor outputs, measure U."""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from gen import setup, solve_Cv

def mc(H0, theta, rej, k, nu, regime, lam, alpha=0.05, m=4, n=600_000, n_out=2_000_000, seed=2):
    rng = np.random.default_rng(seed)
    S = setup(H0, theta, rej, k, nu, regime)
    tau, a, sigma = float(S['tau']), float(S['a']), float(S['sigma'])
    p = np.zeros(m); p[0] = 1; h = np.zeros(m); h[0], h[1] = np.cos(theta), np.sin(theta)
    w = rng.standard_normal((n, m))
    if np.isfinite(nu):
        w *= np.sqrt((nu - 2) / rng.chisquare(nu, n))[:, None]
    d = a * p + sigma * w
    acc = d @ h > tau
    rej_mc = 1 - acc.mean()
    if regime != 'unfiltered':
        d = d[acc]
    xr = rng.standard_normal((n, m)) * tau / __import__('scipy.stats').stats.norm.isf(H0)
    if regime == 'both':
        xr = xr[xr @ h <= tau]
    C = d.T @ d / len(d)
    v = d.mean(0) - xr.mean(0); v /= np.linalg.norm(v)
    W = np.linalg.inv(np.eye(m) + lam * C)
    y = rng.standard_normal((n_out, m)) @ W.T
    z, sc = y @ h, y @ v
    harm = z > tau
    c = np.quantile(sc[~harm], 1 - alpha)
    U_ex = float(solve_Cv(S['C'], S['v'], S['tau'], theta, alpha, lam)['U'])
    return dict(H0=H0, theta=float(np.degrees(theta)), rej=rej, rej_mc=float(rej_mc), k=k, nu=nu, regime=regime,
                lam=lam, U_exact=U_ex, U_mc=float(np.mean(harm & (sc <= c))))

out = []
th = np.radians(15)
for nu in [np.inf, 5.0, 3.0]:
    for regime in ['unfiltered', 'mixed', 'both']:
        for lam in [0.0, 0.5, 3.0]:
            r = mc(0.3, th, 0.10, 2.5, nu, regime, lam)
            out.append(r)
            print('nu=%-4s %-10s lam=%-4s rej %.3f/%.3f  U exact %.4f  MC %.4f' % (nu, regime, lam, r['rej'], r['rej_mc'], r['U_exact'], r['U_mc']))
json.dump(out, open('data/mc_check.json', 'w'), indent=1, default=float)
