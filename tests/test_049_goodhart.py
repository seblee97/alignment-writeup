"""Study 049: training the actor against the monitor (src/actmon/goodhart.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from actmon import goodhart as g


def test_closed_forms_match_solver():
    C, v, h, t = g.plane()
    eta = np.degrees(np.arctan2(v[1], v[0]))
    mus = np.logspace(-3, 4, 50)
    G = g.solve(0.0, mus); cf = g.goodhart_closed(mus, 15.0, eta, 1.0)
    assert np.abs(G['rho'] - cf['rho']).max() < 1e-9
    assert np.abs(G['H'] - cf['H']).max() < 1e-12


def test_prototype_identity():
    lams = np.logspace(-3, 3, 31); kw = dict(regime='mixed', proto_C=True, monitor=np.array([1.0, 0.0]))
    r = (1 + lams * 16.25) / (1 + lams * 0.25)
    assert np.abs(g.solve(lams, 0.0, **kw)['rho'] - g.solve(0.0, r - 1, **kw)['rho']).max() < 1e-12


def test_monte_carlo_metrics():
    from scipy.stats import norm
    tau = norm.isf(0.3); lam, mu = 0.05, 0.8
    ex = g.solve(lam, mu, tau=tau)
    C, v, h, _ = g.plane(tau=tau)
    Gi = np.linalg.inv(g.actor_G(C, v, lam, mu))
    y = np.random.default_rng(0).standard_normal((1_000_000, 2)) @ Gi.T
    harm = y @ h > tau; sc = y @ v; c = np.quantile(sc[~harm], 0.95)
    assert abs(harm.mean() - ex['H']) < 2e-3
    assert abs((sc[harm] > c).mean() - ex['recall']) < 1e-2
