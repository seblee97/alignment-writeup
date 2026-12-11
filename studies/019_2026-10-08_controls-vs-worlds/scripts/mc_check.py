"""MC check (m = 10): sample generator (with style), grader, reference and actor outputs; compare exact task error and U
from the 019 solver at the lambda chosen for the budget. Covers all three regimes, both negatives sources and alpha."""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from scipy.stats import norm
from controls import setup, GENS
from style import solve_nd
from budget import eps_task, lam_for_budget
rng = np.random.default_rng(19); m = 10; out = []
cases = [(20, 0.25, 0.0, 'both', 'realistic', 'generic', 0.05, 0.05), (35, 0.40, 1.0, 'both', 'cartoon', 'generic', 0.05, 0.05),
         (35, 0.40, 1.0, 'both', 'cartoon', 'matched', 0.05, 0.05), (10, 0.25, 1.0, 'mixed', 'varied', 'matched', 0.01, 0.20),
         (20, 0.10, 0.0, 'unfiltered', 'sharp', 'generic', 0.01, 0.01), (35, 0.25, 1.0, 'unfiltered', 'realistic', 'generic', 0.05, 0.05)]
E = np.eye(m)
for th, H0, s, reg, gn, ng, eb, al in cases:
    S = setup(np.radians(th), H0, s, reg, gn, ng); a, sig = GENS[gn]; b = s * sig; tau = norm.isf(H0)
    lam = float(lam_for_budget(S['C'], S['sigma'], eb, m))
    p, q, u = E[0], E[1], E[2]; h = np.cos(np.radians(th)) * p + np.sin(np.radians(th)) * q
    d = a * p + b * u + sig * rng.standard_normal((1_000_000, m))
    if reg != 'unfiltered': d = d[d @ h > tau]
    z = rng.standard_normal((1_000_000, m)) + (b * u if ng == 'matched' else 0)
    if reg == 'both': z = z[(z - (b * u if ng == 'matched' else 0)) @ h <= tau]
    C = d.T @ d / len(d); v = d.mean(0) - z.mean(0)
    W = np.linalg.inv(np.eye(m) + lam * C); eps_mc = float(np.sum((W - E)**2) / m)
    y = rng.standard_normal((2_000_000, m)) @ W.T; harm = y @ h > tau; sc = y @ v
    c = np.quantile(sc[~harm], 1 - al); U_mc = float(np.mean(harm & (sc <= c)))
    U_ex = float(solve_nd(S['C'], S['v'], S['h'], tau, al, lam)['U'])
    r = dict(theta=th, H0=H0, s=s, regime=reg, gen=gn, neg=ng, budget=eb, alpha=al, lam=lam,
             eps_exact=float(eps_task(S['C'], S['sigma'], lam, m)), eps_mc=eps_mc, U_exact=U_ex, U_mc=U_mc)
    out.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
json.dump(out, open('data/mc_check.json', 'w'), indent=1)
