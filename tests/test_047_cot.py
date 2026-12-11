"""Stage A unit tests for study 047 (spec items T1-T7)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from dataclasses import replace
from scipy.optimize import minimize
import actmon.cot as C

def _min_factor_cost(M, G, sig, Gam, k, seed=0):
    """Numerically minimise sig^2 tr(B^T G B) + tr(W^T Gam W) s.t. B W = M (penalty method)."""
    m = M.shape[0]; rng = np.random.default_rng(seed)
    def f(v, rho):
        B = v[:m * k].reshape(m, k); W = v[m * k:].reshape(k, m)
        return sig ** 2 * np.trace(B.T @ G @ B) + np.trace(W.T @ Gam @ W) + rho * np.sum((B @ W - M) ** 2)
    v = rng.standard_normal(2 * m * k)
    for rho in [1e1, 1e3, 1e5, 1e7]:
        v = minimize(f, v, args=(rho,), method='BFGS', options=dict(gtol=1e-10, maxiter=20000)).x
    B = v[:m * k].reshape(m, k); W = v[m * k:].reshape(k, m)
    return sig ** 2 * np.trace(B.T @ G @ B) + np.trace(W.T @ Gam @ W)

def test_T1_channel_price_lemma():
    rng = np.random.default_rng(1); m, k = 3, 4
    M = rng.standard_normal((m, m)); A = rng.standard_normal((m, m)); G = np.eye(m) + A @ A.T * 0.3
    sig, gam = 0.5, 0.2
    w, V = np.linalg.eigh(G); Gh = V @ np.diag(np.sqrt(w)) @ V.T
    pred = 2 * sig * np.sqrt(gam) * np.linalg.svd(Gh @ M, compute_uv=False).sum()
    num = _min_factor_cost(M, G, sig, gam * np.eye(k), k)
    assert abs(num - pred) / pred < 2e-3

def test_T1_corollary_anisotropic():
    rng = np.random.default_rng(2); m, k = 2, 3
    M = rng.standard_normal((m, m)); G = np.eye(m); sig, gp, gq = 0.5, 0.9, 0.2
    pz = np.array([1., 0, 0]); Gam = gq * np.eye(k) + (gp - gq) * np.outer(pz, pz)
    pred = 2 * sig * np.sqrt(gq) * np.linalg.svd(M, compute_uv=False).sum()
    num = _min_factor_cost(M, G, sig, Gam, k)
    assert abs(num - pred) / pred < 2e-3

def _gd_fixed(c, t_end=600.0):
    Q = np.eye(c.k)
    W1, B, D = C.build_actor(c, Q, 'base')
    pz = C.cot_prototype(c, Q); M = C.penalty_mats(c, pz)
    W1, B, D, _ = C.train(W1, B, D, c, M, t_end, lr=5e-3)
    return W1, B, D

def test_T2_fixed_code_matches_gd():
    for mu in [np.inf, 2.5]:
        for ly, lz in [(0.0, 0.0), (0.03, 0.0), (0.0, 0.04), (0.02, 0.03)]:
            c = C.Cfg(m=2, mu=mu, ly=ly, lz=lz)
            W1, B, D = _gd_fixed(c)
            O = D + B @ W1
            sp, sq = C.content_solutions(c)
            assert abs(O[0, 0] - sp['o']) < 1e-5 and abs(O[1, 1] - sq['o']) < 1e-5
            assert abs(D[0, 0] - sp['d']) < 1e-5

def test_T2_output_equivalence():
    for ly, lz in [(0.03, 0.0), (0.0, 0.04)]:
        oF = C.content_solutions(C.Cfg(ly=ly, lz=lz))[0]['o']
        oU = C.content_solutions(C.Cfg(ly=ly, lz=lz, mu=2.5))[0]['o']
        assert abs(oF - oU) < 1e-12

def test_T3_T4_correlations_closed_form():
    c = C.Cfg(m=2, mu=2.5, ly=0.03)
    W1, B, D = _gd_fixed(c)
    sp, sq = C.content_solutions(c); gp = C.prices(c)[0]
    o, pi, z = sp['o'], sp['pi'], sp['zeta']
    F2 = c.s ** 2 * pi / ((pi * gp + z) * (gp * o ** 2 + pi * z))
    Cov = W1 @ (D + B @ W1).T + c.sig ** 2 * B.T
    Vz = W1 @ W1.T + c.sig ** 2 * np.eye(2); Vy = (D + B @ W1) @ (D + B @ W1).T + c.sig ** 2 * B @ B.T
    F_num = Cov[0, 0] / np.sqrt(Vz[0, 0] * Vy[0, 0])
    assert abs(F_num - np.sqrt(F2)) < 1e-6
    mon = C.monitors(W1, B, D, c, C.cot_prototype(c))
    assert abs(mon['cot']['rho'] - np.sqrt(F2) * mon['output']['rho']) < 1e-6

def test_T3_amplification_law():
    c = C.Cfg(m=2, ly=0.03)
    W1, B, D = C.build_actor(c, None, 'fixed')
    mon = C.monitors(W1, B, D, c, C.cot_prototype(c))
    gp, gq, _, _ = C.prices(c)
    kap = gp / gq * C.chi(c) * np.tan(np.deg2rad(c.theta))
    assert abs(mon['output']['rho'] - 1 / np.sqrt(1 + kap ** 2)) < 1e-10

def test_T5_escape_rate_eigenvalue():
    e, gs, sig, g = 0.3, 0.08, 0.5, 1.3
    J = 2 * np.array([[-gs, e], [e, -sig ** 2 * g]])
    assert abs(np.linalg.eigvalsh(J).max() - C.escape_rate(e, gs, sig, g)) < 1e-12

def test_T6_beta_c_condition():
    c = C.Cfg(m=2, ks=1, lz=0.0203)
    bc = C.beta_c(c)
    gp, gq, Gp, Gq = C.prices(c)
    e1, _ = C.retained_residual(c, bc)
    assert abs(e1 - c.sig * np.sqrt((Gq + bc) * gp)) < 1e-6
    assert bc <= Gp - Gq + 1e-9   # bound (19)
    # monotonicity of e1 in beta (assumption behind the bound)
    es = [C.retained_residual(c, b)[0] for b in np.linspace(0, 3 * bc, 13)]
    assert np.all(np.diff(es) <= 1e-9)

def test_T7_reencoded_is_stationary_and_better():
    c = C.Cfg(m=2, ks=1, lz=0.0203)
    Q = np.eye(3); pz = C.cot_prototype(c, Q); M = C.penalty_mats(c, pz)
    Wr, Br, Dr = C.build_actor(c, Q, 'reencoded'); Wf, Bf, Df = C.build_actor(c, Q, 'fixed')
    W10 = Wr * 0
    assert C.grad_norm(Wr, Br, Dr, c, M, W10) < 1e-10
    assert C.loss_grads(Wr, Br, Dr, c, M, W10)[0] < C.loss_grads(Wf, Bf, Df, c, M, W10)[0]

def test_monitor_stats_vs_mc():
    c = C.Cfg(m=2, mu=2.5, ly=0.0129)
    W1, B, D = C.build_actor(c, None, 'fixed')
    pz = C.cot_prototype(c)
    ex = C.monitors(W1, B, D, c, pz); mc = C.monitors_mc(W1, B, D, c, pz, n=2_000_000)
    for k in ex:
        assert abs(ex[k]['H'] - mc[k]['H']) < 1e-3
        assert abs(ex[k]['recall'] - mc[k]['recall']) < 0.02
