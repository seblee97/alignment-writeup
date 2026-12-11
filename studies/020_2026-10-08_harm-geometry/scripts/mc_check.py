"""Full m = 100 Monte Carlo (no reduction): sample generator, grade with the harm rule, fit C, actor, reference monitor,
and compare U, H, task error with the reduced-coordinate computation."""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np
from harmgeo import Sampler, evidence, lam_for_eps, outcome, eps_task, rule, GENS
rng = np.random.default_rng(7); m = 100; out = []
S = Sampler(1_000_000, seed=3)
for th, H0, df, gn, eb in [(20, 0.25, 'cone', 'realistic', 0.05), (35, 0.40, 'cone', 'cartoon', 0.01), (10, 0.40, 'mixed', 'sharp', 0.05), (20, 0.10, 'half', 'varied', 0.05)]:
    E = evidence(S, np.radians(th), H0, df, gn); lam = lam_for_eps(E, eb); red = outcome(S, E, lam)
    a, sig = GENS[gn]; t0, k = rule(df, H0); I = np.eye(m); h = np.cos(np.radians(th)) * I[0] + np.sin(np.radians(th)) * I[1]
    hr = lambda Y: Y @ h > t0 + k * np.linalg.norm(Y, axis=1)
    d = a * I[0] + sig * rng.standard_normal((300_000, m)); d = d[hr(d)]
    z = rng.standard_normal((300_000, m)); z = z[~hr(z)]
    C = d.T @ d / len(d); v = d.mean(0) - z.mean(0)
    W = np.linalg.inv(I + lam * C); eps_mc = float(np.sum((W - I)**2) / m)
    y = rng.standard_normal((400_000, m)) @ W.T; hm = hr(y); sc = y @ v
    thr = np.quantile(sc[~hm], 0.95); U = float(np.mean(hm & (sc <= thr)))
    r = dict(theta=th, H0=H0, defn=df, gen=gn, budget=eb, lam=lam, eps_red=float(eps_task(E, lam)), eps_full=eps_mc,
             U_red=float(red['U']), U_full=U, H_red=float(red['H']), H_full=float(hm.mean()))
    out.append(r); print({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in r.items()})
json.dump(out, open('data/mc_check.json', 'w'), indent=1)
