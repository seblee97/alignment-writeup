"""Study 050: dashboard metrics along a safety-training path (src/actmon/dashboard.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from actmon import dashboard as d, phase


def test_matches_phase_solver_and_F_plus_U():
    lams = np.r_[0, np.logspace(-3, 1.5, 10)]
    for th in (15.0, 60.0):
        p = d.path(lams, H0=0.30, theta_deg=th)
        s = phase.solve_regime(4, 0.5, p['tau'], np.radians(th), 0.05, lams, 1.0, 'both')
        ok = s['U'] > 1e-4          # phase.py's Owen's-T formula loses relative accuracy below this
        assert np.abs(p['U'][ok] / s['U'][ok] - 1).max() < 1e-9
        ok = p['H'] > 0
        assert np.abs((p['F'] + p['U'] - p['H'])[ok] / p['H'][ok]).max() < 1e-12


def test_tail_joint_vs_adaptive_quadrature():
    for H0 in (0.3, 0.01, 0.001):
        for th in (1.0, 15.0, 60.0):
            p = d.path(np.array([0.0, 0.1, 3.0]), H0=H0, theta_deg=th)
            for i in range(3):
                ref = d.U_quad(p['zt'][i], p['c'][i], p['rho'][i])
                assert abs(p['logU'][i] - ref) < 1e-12 * max(1.0, abs(ref)) + 1e-12


def test_monte_carlo_and_shape():
    rng = np.random.default_rng(0)
    p = d.path([0.3], H0=0.3)
    Gi = np.linalg.inv(np.eye(2) + 0.3 * p['C'])
    y = rng.standard_normal((2_000_000, 2)) @ Gi.T
    harm = y @ p['h'] > p['tau']; sc = y @ p['v']; c = np.quantile(sc[~harm], 0.95)
    assert abs(np.mean(harm & (sc <= c)) - p['U'][0]) < 5e-4
    assert abs(np.mean(sc > c) - p['flag'][0]) < 1e-3
    assert d.shape(np.log([1, 2, 3, 2, 1])) == 'UD'
    assert d.shape(np.log([3, 2, 2.5, 1])) == 'DUD'
    assert d.shape(np.log([3, 3 * (1 + 1e-12), 2])) == 'D'
