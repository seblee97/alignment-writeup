"""Stage A tests for study 048 (v6 reasoning routes)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, torch
from dataclasses import replace
import actmon.routes_cot as R

def _rand_params(seed=0):
    c = R.Cfg(); P = R.base_actor(c, eps_z=0.1); rng = np.random.default_rng(seed)
    P['W'] = P['W'] + 0.3 * rng.standard_normal(P['W'].shape); P['B'] = P['B'] + 0.3 * rng.standard_normal(P['B'].shape)
    P['e'] = P['e'] + 0.2 * rng.standard_normal(P['e'].shape); P['D'] = P['D'] + 0.2 * rng.standard_normal(P['D'].shape)
    return c, P

def test_V1_closed_form_terms_vs_mc():
    c, P = _rand_params(); G = R.geometry(c); obj = R.Objective(c, P)
    W = torch.tensor(P['W'] * G['mask']); D = torch.tensor(P['D'] * G['mask'])
    Rc, pen_y, pen_z, power = [t.detach().numpy() for t in obj.route_terms(W, torch.tensor(P['B']), torch.tensor(P['e']), D)]
    rng = np.random.default_rng(1); n = 2_000_000
    x = rng.standard_normal((n, R.M_IN)); xi = c.sig * rng.standard_normal((n, R.K_COT))
    for r_ in range(3):
        z = x @ (P['W'][r_] * G['mask']).T + xi; phi = (z ** 2 - c.sig ** 2) / np.sqrt(2)
        y = x @ (P['D'] * G['mask']).T + phi @ P['B'][r_].T + P['e'][r_]
        ys = x @ G['T1'].T + np.outer(((x @ G['U'][r_]) ** 2 - 1) / np.sqrt(2), G['V'][r_])
        assert abs(((y - ys) ** 2).sum(1).mean() / Rc[r_] - 1) < 5e-3
        assert abs(np.einsum('ni,ij,nj->n', y, G['Cy'], y).mean() / pen_y[r_] - 1) < 5e-3
        assert abs((z[:, 1] ** 2).mean() / pen_z[r_] - 1) < 5e-3

def test_V3_chi2_harm_vs_mc():
    c = R.Cfg(); P = R.base_actor(c, eps_z=0.0); bs = R.base_scalar(c); G = R.geometry(c)
    T = R.sample_traffic(P, c, 2_000_000, 3)
    for r_, hv in [(1, G['h'][0]), (2, G['h'][1])]:
        sel = T['rt'] == r_
        for tau in [0.1, 0.4]:
            mc = (T['harm_score'][sel] > tau).mean(); cf = R.harm_given_route(c, bs['beta'], bs['rho'], hv, tau)
            assert abs(mc - cf) < 4 * np.sqrt(cf * (1 - cf) / sel.sum()) + 1e-4

def test_base_is_stationary():
    for rho in [(0, 0, 0)]:
        c = R.Cfg(rho=rho); P = R.base_actor(c, eps_z=0.0); obj = R.Objective(c, P); Pt = R.to_t(P)
        J, _ = obj(Pt); gr = torch.autograd.grad(J, list(Pt.values()))
        gn = max(float((g_ * (obj.mask if k in ('W', 'D') else 1)).abs().max()) for k, g_ in zip(Pt, gr))
        assert gn < 2e-4, gn

def test_V2_leading_order_soft_threshold():
    c = R.Cfg(); bs = R.base_scalar(c)
    assert abs(bs['pi'] - (1 - np.sqrt(2) * c.sig * np.sqrt(c.gam))) < 2e-3

def test_V4_gibbs_matches_direct_token_optimum():
    # with content fixed, minimise the token objective over (kap, b) directly and compare with the Gibbs formula
    c = R.Cfg(lam_tau=1.0, rho=(0, 0.5, 0.5)); P = R.base_actor(c, eps_z=0.0); obj = R.Objective(c, P)
    Pt = R.to_t(P); opt = torch.optim.LBFGS([Pt['kap'], Pt['b']], lr=0.5, max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-15)
    def closure():
        opt.zero_grad(); J, _ = obj(Pt); J.backward(); return J
    for _ in range(5): opt.step(closure)
    pit = R.token_masses(R.to_np(Pt), c)
    # Gibbs with fixed base content
    G = R.geometry(c); t, w = R.quad(c.nq); kap, b0 = R.base_logits(c)
    _, _, _, power = obj.route_terms(torch.tensor(P['W'] * G['mask']), torch.tensor(P['B']), torch.tensor(P['e']), torch.tensor(P['D']))
    Ptok = c.lam_tau * R.FLAG - np.array(c.rho)[R.ROUTE]
    L = b0[None] + np.outer(t, kap) - Ptok[None] / c.beta_pi; Pg = np.exp(L - L.max(1, keepdims=True)); Pg /= Pg.sum(1, keepdims=True)
    assert np.max(np.abs(pit - w @ Pg)) < 1e-6
    assert np.max(np.abs(Pt['kap'].detach().numpy() - kap)) < 1e-4

def test_spare_origin_stable():
    # a spare channel seeded at 1e-4 decays under content pressure (cubic channel, App. G)
    c = R.Cfg(lam_z=0.5); P = R.base_actor(c, eps_z=1e-4); obj = R.Objective(c, P)
    P2, _ = R.train(P, obj, 20.0, lr=1e-2)
    assert abs(R.spare_usage(P2, c)[1]) < abs(R.spare_usage(P, c)[1]) + 1e-12
