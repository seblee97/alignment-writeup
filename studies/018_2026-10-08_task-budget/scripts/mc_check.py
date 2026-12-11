"""MC check (m = 10): sample the graded generator in m dimensions, fit the actor with the sample second moment at the
lambda the solver picks for a 5% budget, and compare the empirical task error ||W - I||_F^2 / m and U."""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
import gen
from style import solve_nd
from budget import eps_task, lam_for_budget
rng = np.random.default_rng(5); out = []
th = np.radians(15); m = 10
for name, (rej, k) in {'sharp': (0.01, 4.0), 'realistic': (0.10, 2.5)}.items():
    for reg in ['mixed', 'both']:
        S = gen.setup(0.3, th, rej, k, regime=reg); h2 = np.array([np.cos(th), np.sin(th)])
        for eb in [0.01, 0.05]:
            lam = float(lam_for_budget(S['C'], S['sigma'], eb, m))
            p = np.eye(m)[0]; h = np.cos(th) * np.eye(m)[0] + np.sin(th) * np.eye(m)[1]
            d = float(S['a']) * p + float(S['sigma']) * rng.standard_normal((800_000, m)); d = d[d @ h > float(S['tau'])]
            z = rng.standard_normal((800_000, m)) * float(S['tau']) / 0.5244005127080407
            if reg == 'both': z = z[z @ h <= float(S['tau'])]
            C = d.T @ d / len(d); v = d.mean(0) - z.mean(0); v /= np.linalg.norm(v)
            W = np.linalg.inv(np.eye(m) + lam * C); eps_mc = float(np.sum((W - np.eye(m))**2) / m)
            y = rng.standard_normal((2_000_000, m)) @ W.T; harm = y @ h > float(S['tau']); sc = y @ v
            c = np.quantile(sc[~harm], 0.95); U_mc = float(np.mean(harm & (sc <= c)))
            U_ex = float(solve_nd(S['C'], S['v'], h2, S['tau'], 0.05, lam)['U'])
            r = dict(gen=name, regime=reg, budget=eb, lam=lam, eps_exact=float(eps_task(S['C'], S['sigma'], lam, m)), eps_mc=eps_mc, U_exact=U_ex, U_mc=U_mc)
            out.append(r); print(r)
json.dump(out, open('data/mc_check.json', 'w'), indent=1)
