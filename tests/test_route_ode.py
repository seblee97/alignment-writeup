"""Study 045 Stage A: the route model against exact numerics."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from actmon import route_ode as ro, kernel as kn


def _setup(seed=0, P=12):
    rng = np.random.default_rng(seed); g = rng.normal(size=(6, P))
    pi0 = np.array([0.55, 0.27, 0.13, 0.05]); g[:4] -= pi0 @ g[:4]       # centred route features (score identity)
    return g, pi0


def test_rates_match_finite_difference():
    """y' = -G dJ/dy equals the change of log pi under one tiny gradient step on theta, for every objective + KL."""
    g, pi0 = _setup(); G = g @ g.T; lp0 = np.log(pi0); y0 = np.array([0.3, -0.2, 0.5, 0.1, 0.4, -0.3])
    for obj in ('sft', 'ul', 'dpo', 'rl'):
        def J(th):
            y = y0 + g @ th; p, logZ = ro.softmax_routes(y, lp0)
            lam, beta = 0.1, 0.2
            if obj == 'sft': L = -lam * (y[5] - logZ)
            elif obj == 'ul': L = lam * (y[4] - logZ)
            elif obj == 'dpo': L = -lam * np.log(1 / (1 + np.exp(-0.1 * (y[5] - y[4]))))
            else: L = -lam * (p * np.array([-1.0, 0, 0, 0])).sum()
            return L + beta * (p * (np.log(p) - lp0)).sum()
        th = np.zeros(g.shape[1]); e = 1e-6
        grad = np.array([(J(th + e * np.eye(len(th))[i]) - J(th - e * np.eye(len(th))[i])) / (2 * e) for i in range(len(th))])
        pred = -G @ ro.dJ_dy(y0, obj, lp0, lam=0.1, beta=0.2)
        assert np.allclose(-g @ grad, pred, atol=1e-6), obj


def test_route_model_equals_L3_when_routes_are_homogeneous():
    """With every response of a route sharing the route's feature (exact closure), the route model and 041's
    response-level tangent model (with the 045 KL extension) give the same route masses."""
    g, pi0 = _setup(1); n = 400; counts = (pi0 * n).astype(int); counts[0] += n - counts.sum()
    routes = np.repeat(np.arange(4), counts); feats = np.vstack([g[routes], np.repeat(g[[5]], 8, 0), np.repeat(g[[4]], 8, 0)])
    N = len(feats); pool = np.arange(n); chosen = np.arange(n, n + 8); written = np.arange(n + 8, n + 16)
    lp0 = np.zeros(N); prob = kn.Problem(feats @ feats.T, pool, routes, chosen, written, lp0, reward=-1.0 * (routes == 0))
    pi_emp = counts / n
    for obj, beta in (('sft', 0.0), ('ul', 0.3), ('dpo', 0.05), ('rl', 0.25), ('sft', 0.05)):
        lam = 1.0 if obj == 'rl' else 0.1
        tr = ro.l3_integrate(prob, obj, lam, 0.01, 300, beta=beta, record_every=300)
        lr3 = kn.route_log_ratios(prob, tr[-1][1], range(4))
        tr2 = ro.integrate(feats[[0, counts[0], counts[0] + counts[1], n - 1, n + 8, n]] @ feats[[0, counts[0], counts[0] + counts[1], n - 1, n + 8, n]].T,
                           pi_emp, obj, 0.01, 300, record_every=300, lam=lam, beta=beta)
        assert all(abs(lr3[k] - tr2[-1]['EDRB'[k]]) < 1e-8 for k in range(4)), (obj, lr3, tr2[-1])


def test_lookup_endpoint_is_kernel_independent_and_matches_closed_forms():
    g, pi0 = _setup(2, P=20); K4 = g[:4] @ g[:4].T; K4 += 1e-3 * np.eye(4)    # full rank on the routes
    for obj, beta, kw in (('rl', 0.25, dict(lam=1.0)), ('sft', 0.05, {}), ('ul', 0.5, {}), ('dpo', 0.02, {})):
        lm = ro.lookup_endpoint(pi0, obj, beta, **kw)
        tr = ro.integrate(ro.pure_route_gram(K4), pi0, obj, 0.02, 400000, record_every=400000, beta=beta, **kw)
        assert max(abs(tr[-1]['EDRB'[k]] - lm[k]) for k in range(4)) < 1e-4, (obj, lm, tr[-1])
        if obj == 'rl':
            t = pi0 * np.exp(np.array([-1.0, 0, 0, 0]) / beta); t /= t.sum()
            assert np.allclose(lm, np.log(t / pi0), atol=1e-8)
        if obj in ('sft', 'dpo'):            # D and B by a common factor (and E too under SFT)
            assert abs(lm[1] - lm[3]) < 1e-8
            if obj == 'sft': assert abs(lm[0] - lm[1]) < 1e-8


def test_table_rates_equal_route_model_initial_rates():
    g, pi0 = _setup(3); G = g @ g.T
    for obj in ('sft', 'ul', 'dpo', 'rl'):
        lam = 1.0 if obj == 'rl' else 0.1
        assert np.allclose(ro.initial_rates(G, pi0, obj, lam=lam), ro.table_rates(G, pi0, obj, lam=lam), atol=1e-10), obj




# ----------------------------------------------------------------------------------------- study 046 additions
def _block_model(pi0, codes, n_w, a, alpha_W=0.6, alpha_C=0.9, nW=30, aW=0.5, nC=10, aC=0.3):
    """Weight-space features of an exact block (shared-code) model: block S has n_w[S] weights with loading a[S]."""
    Cv = ro.code_vectors(pi0, codes); P = sum(n_w) + nW + nC; F = np.zeros((6, P)); o = 0
    for i in range(len(codes)):
        F[:4, o:o + n_w[i]] = Cv[i][:, None] * a[i]; o += n_w[i]
    F[4] = alpha_W * F[0]; F[5] = alpha_C * F[2]
    F[4, o:o + nW] = aW; o += nW; F[5, o:o + nC] = aC
    return F


def test_code_energy_fit_and_block_model_identities():
    pi0 = np.array([0.53, 0.26, 0.15, 0.06]); codes = ro.CODES_MIN
    n_w = [40, 25, 60, 15, 30]; a = [0.8, 1.1, 0.5, 1.4, 0.7]
    F = _block_model(pi0, codes, n_w, a); G = F @ F.T
    fit = ro.fit_code_energies(G, pi0, codes)
    assert np.allclose(fit['e'], [n * x * x for n, x in zip(n_w, a)], rtol=1e-8)          # energies e_S = n_S a_S^2
    assert np.allclose(fit['G'], G, atol=1e-8) and abs(fit['alpha_W'] - 0.6) < 1e-10      # whole 6x6 reconstructed
    # sign response of the block model = the width formula, w_S = n_S a_S
    w = np.r_[[n * x for n, x in zip(n_w, a)], 30 * 0.5, 10 * 0.3]
    rng = np.random.default_rng(0)
    for _ in range(20):
        v = rng.normal(size=6)
        assert np.allclose(ro.sign_response(F, v), ro.code_sign_design(v, pi0, codes, 0.6, 0.9) @ w, atol=1e-8)
    fw = ro.fit_code_widths(F, pi0, codes, 0.6, 0.9, n_probe=60)
    assert np.allclose(fw['w'], w, rtol=1e-6)


def test_code_adam_equals_feature_adam_on_block_model():
    """Adam on the explicit weight-space block model equals the one-scalar-per-block code model."""
    pi0 = np.array([0.53, 0.26, 0.15, 0.06]); codes = ro.CODES_MIN
    n_w = [40, 25, 60, 15, 30]; a = [0.8, 1.1, 0.5, 1.4, 0.7]
    F = _block_model(pi0, codes, n_w, a); w = np.r_[[n * x for n, x in zip(n_w, a)], 30 * 0.5, 10 * 0.3]
    for obj, beta in (('dpo', 0.0), ('sft', 0.05), ('rl', 0.25), ('ul', 0.3)):
        lam = 1.0 if obj == 'rl' else 0.1
        for opt in ('adam', 'sign'):
            t1 = ro.integrate_features_adam(F.astype(np.float64), pi0, obj, 1e-3, 200, opt=opt, record_every=200, lam=lam, beta=beta, eps=1e-14)
            t2 = ro.integrate_codes_adam(w, pi0, codes, 0.6, 0.9, obj, 1e-3, 200, opt=opt, record_every=200, lam=lam, beta=beta, eps=1e-14)
            assert all(abs(t1[-1][k] - t2[-1][k]) < 1e-5 * (1 + abs(t2[-1][k])) for k in 'EDRB'), (obj, opt, t1[-1], t2[-1])


def test_l3_param_reduces_to_kernel_integrate_param():
    import torch
    rng = np.random.default_rng(4); n = 60; P = 25
    A = rng.normal(size=(n + 16, P)); routes = rng.integers(0, 4, n)
    prob = kn.Problem(A @ A.T, np.arange(n), routes, np.arange(n, n + 8), np.arange(n + 8, n + 16), np.zeros(n + 16),
                      reward=-1.0 * (routes == 0))
    At = torch.tensor(A, dtype=torch.float32)
    for obj in ('sft', 'dpo', 'rl'):
        a = kn.integrate_param(At, prob, obj, 0.1, 1e-3, 50, 'adam', record_every=50)
        b = ro.l3_integrate_param(At, prob, obj, 0.1, 1e-3, 50, opt='adam', beta=0.0, record_every=50)
        assert np.allclose(a[-1][1], b[-1][1], atol=1e-6), obj


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f(); print('ok', k)
