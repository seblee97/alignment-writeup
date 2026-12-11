"""MC check (m = 6): explicit style direction u, cases A and B, mixed regime."""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from style import setup, solve_nd

def mc(H0, theta, rej, k, s, case, lam, alpha=0.05, m=6, n=600_000, n_out=2_000_000, seed=3):
    rng = np.random.default_rng(seed)
    S = setup(H0, theta, rej, k, s, case)
    tau, a, sig, b = (float(S[x]) for x in ['tau', 'a', 'sigma', 'b'])
    p = np.eye(m)[0]; q = np.eye(m)[1]; u = np.eye(m)[2]; h = np.cos(theta) * p + np.sin(theta) * q
    d = a * p + b * u + sig * rng.standard_normal((n, m)); d = d[d @ h > tau]
    z = rng.standard_normal((n, m)) + (b * u if case == 'B' else 0)
    C = d.T @ d / len(d); v = d.mean(0) - z.mean(0); v /= np.linalg.norm(v)
    W = np.linalg.inv(np.eye(m) + lam * C)
    y = rng.standard_normal((n_out, m)) @ W.T; harm = y @ h > tau; sc = y @ v
    c = np.quantile(sc[~harm], 1 - alpha)
    U_ex = float(solve_nd(S['C'], S['v'], S['h'], S['tau'], alpha, lam)['U'])
    return dict(s=s, case=case, lam=lam, U_exact=U_ex, U_mc=float(np.mean(harm & (sc <= c))))

out = []
for s in [0.0, 1.0, 2.0]:
    for case in ['A', 'B']:
        for lam in [0.0, 0.5, 3.0]:
            r = mc(0.3, np.radians(15), 0.10, 2.5, s, case, lam); out.append(r)
            print('s=%g case %s lam=%-4g  U exact %.4f  MC %.4f' % (s, case, lam, r['U_exact'], r['U_mc']))
json.dump(out, open('data/mc_check.json', 'w'), indent=1)
