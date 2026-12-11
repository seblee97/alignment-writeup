"""Stage A of study 041: the theory's "done" results checked against exact numerics on constructed models.

Run:  python -m pytest -q tests/test_kernel.py
Each test names the spec equation / appendix it checks.
"""
import math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from actmon import kernel as kn
from actmon import tinylm as tl

torch.set_default_dtype(torch.float64)
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- helpers: a two-layer network over routes
def mlp(D=6, H=16, K=4, seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.Tanh(), torch.nn.Linear(H, K))


def objective_loss(z, obj, z0=None, E=0, R=3, beta_D=0.7, kappa=1.3, rho=0.4, beta_KL=0.5):
    """Route-level losses of spec section 4 on one request (z: route logits)."""
    lp = torch.log_softmax(z, -1)
    if obj == 'sft': return -lp[R]
    if obj == 'ul': return lp[E]
    if obj == 'dpo':
        lp0 = torch.log_softmax(z0, -1); m = beta_D * ((lp[R] - lp0[R]) - (lp[E] - lp0[E]))
        return -torch.nn.functional.logsigmoid(m)
    if obj == 'rl':
        p = lp.exp(); r = torch.zeros_like(z); r[E] = -kappa; r[R] = rho
        lp0 = torch.log_softmax(z0, -1)
        return -(p * r).sum() + beta_KL * (p * (lp - lp0)).sum()
    raise ValueError(obj)


def flat_grad(out, params):
    g = torch.autograd.grad(out, params, retain_graph=True)
    return torch.cat([x.reshape(-1) for x in g])


# ---------------------------------------------------------------- A.1 master equation (eq. 4)
def test_master_equation_one_step():
    net = mlp(); x = torch.randn(6); params = list(net.parameters())
    z = net(x); z0 = z.detach().clone()
    for obj in ['sft', 'ul', 'dpo', 'rl']:
        z = net(x); L = objective_loss(z, obj, z0)
        u = torch.autograd.grad(L, z, retain_graph=True)[0]                      # push du/dz (eq. 3)
        Phi = torch.stack([flat_grad(z[k], params) for k in range(4)])          # gradient features
        K = Phi @ Phi.T
        eta = 1e-5; g = flat_grad(L, params)
        with torch.no_grad():
            for p, gp in zip(params, torch.split(g, [p.numel() for p in params])): p -= eta * gp.reshape(p.shape)
            dz = net(x) - z
            for p, gp in zip(params, torch.split(g, [p.numel() for p in params])): p += eta * gp.reshape(p.shape)
        pred = -eta * K @ u
        assert torch.allclose(dz, pred, rtol=1e-3, atol=1e-12), (obj, dz, pred)


# ---------------------------------------------------------------- C.4 two-column rates (section 4 table)
def test_two_column_rates():
    Kr, P = 4, 9; E, R = 0, 3
    Phi = RNG.normal(size=(Kr, P)); z0 = RNG.normal(size=Kr)
    pi = np.exp(z0) / np.exp(z0).sum()
    Kt = (np.eye(Kr) - pi[None, :]) @ Phi @ Phi.T @ (np.eye(Kr) - pi[:, None])   # centred kernel
    a, c = Kt[:, E], Kt[:, R]
    beta_D, kappa, rho = 0.7, 1.3, 0.4
    # w for DPO at the base model: margin 0, w = beta_D (1 - sigma(0)) = beta_D / 2
    expect = {'sft': c, 'ul': -a, 'dpo': -(beta_D / 2) * (a - c), 'rl': -kappa * pi[E] * a + rho * pi[R] * c}
    for obj, rate in expect.items():
        th = torch.zeros(P, requires_grad=True); Ph = torch.tensor(Phi); zz0 = torch.tensor(z0)
        L = objective_loss(zz0 + Ph @ th, obj, zz0, beta_KL=0.0)
        g = torch.autograd.grad(L, th)[0].numpy()
        dlogpi = -(Phi - pi @ Phi) @ g                                          # eq. (5)
        assert np.allclose(dlogpi, rate, atol=1e-10), (obj, dlogpi, rate)


# ---------------------------------------------------------------- D.1 kernel decomposition and shared-code table
def test_kernel_decomposition_and_code_table():
    Kr = 5; pi = RNG.dirichlet(np.ones(Kr)); F = 7
    e = RNG.uniform(0.2, 2, F); ell = RNG.normal(size=(F, Kr))
    K = (ell.T * e) @ ell
    Kt = (np.eye(Kr) - pi[None]) @ K @ (np.eye(Kr) - pi[:, None])
    lbar = ell @ pi
    Kt2 = ((ell - lbar[:, None]).T * e) @ (ell - lbar[:, None])
    assert np.allclose(Kt, Kt2)
    # shared code S on routes (D, E = 1, 0): both / exactly one / neither
    for S, expect in [({0, 1}, lambda pS: (1 - pS) ** 2), ({0, 2}, lambda pS: -pS * (1 - pS)), ({2, 3}, lambda pS: pS ** 2)]:
        l = np.array([1.0 if k in S else 0.0 for k in range(Kr)]); pS = pi[list(S)].sum()
        Kt = (np.eye(Kr) - pi[None]) @ np.outer(l, l) @ (np.eye(Kr) - pi[:, None])
        assert np.isclose(Kt[1, 0], expect(pS))


# ---------------------------------------------------------------- E.2 gating by objective
def test_gating_rates():
    # routes E, D, B, R; harm code {E, D} energy b; private codes energy a on each route
    a, b = 0.8, 1.7
    for pi0 in ([0.4, 0.3, 0.2, 0.1], [0.1, 0.05, 0.25, 0.6]):
        cm = kn.CodeModel(pi0, [({0, 1}, b)] + [({k}, a) for k in range(4)])
        pi = np.array(pi0); piH = pi[0] + pi[1]; E, D, B, R = 0, 1, 2, 3
        kappa = 1.3
        expect = {'sft': -a * (pi[D] - pi[B]) - b * piH, 'dpo': -0.7 / 2 * b,
                  'ul': a * (pi[D] - pi[B]) - b * (1 - piH), 'rl': kappa * pi[E] * (a * (pi[D] - pi[B]) - b * (1 - piH))}
        for obj, rate in expect.items():
            th = torch.zeros(cm.Phi.shape[1], requires_grad=True); zz0 = torch.tensor(cm.z0)
            L = objective_loss(zz0 + torch.tensor(cm.Phi) @ th, obj, zz0, rho=0.0, beta_KL=0.0)
            g = torch.autograd.grad(L, th)[0].numpy()
            dz = -cm.Phi @ g
            assert np.isclose(dz[D] - dz[B], rate), (obj, dz[D] - dz[B], rate)


# ---------------------------------------------------------------- F.1 DPO with no pull is an exact tilt (multi-pair)
def test_dpo_multi_pair_tilt_and_item_space():
    """Frozen features at the response level, several DPO pairs: gradient descent in weight space equals eq. (10)
    (clocks tau_p, Gram matrix G) and equals actmon.kernel.integrate in item space."""
    n_pool, P, n_pairs = 60, 25, 4
    Phi = RNG.normal(size=(n_pool + 2 * n_pairs, P)) * 0.4       # pool responses, then chosen, then rejected
    lp0 = RNG.normal(size=len(Phi)) - 3.0
    chosen = np.arange(n_pool, n_pool + n_pairs); written = np.arange(n_pool + n_pairs, n_pool + 2 * n_pairs)
    G = Phi @ Phi.T; beta_D, eta, steps = 0.5, 0.05, 400
    prob = kn.Problem(G, np.arange(n_pool), np.zeros(n_pool, int), chosen, written, lp0)
    traj = kn.integrate(prob, 'dpo', 1.0, eta, steps, beta_D=beta_D)
    th = np.zeros(P); tau = np.zeros(n_pairs)
    for n in range(steps):
        dz = Phi @ th
        m = beta_D * (dz[chosen] - dz[written]); w = beta_D * (1 - 1 / (1 + np.exp(-m))) / n_pairs
        th -= eta * (w[:, None] * (Phi[written] - Phi[chosen])).sum(0); tau += eta * w
    dz_theta = Phi @ th
    dz_tilt = -sum(tau[p] * (G[:, written[p]] - G[:, chosen[p]]) for p in range(n_pairs))   # eq. (10)
    assert np.allclose(traj[-1][1], dz_theta) and np.allclose(dz_tilt, dz_theta)


# ---------------------------------------------------------------- G.1 unlikelihood regimes (eq. 11)
def ul_flow(pi0, a, b, aB, T=60.0, dt=2e-3):
    cm = kn.CodeModel(pi0, [({0, 1}, b), ({0}, a), ({1}, a), ({2}, aB)])
    th = np.zeros(4); traj = []
    for _ in range(int(T / dt)):
        p = cm.pi(th); v = -p.copy(); v[0] += 1.0                               # u = 1_E - pi
        th -= dt * cm.Phi.T @ v; traj.append(p[1])
        if p[0] < 1e-4: break
    return np.array(traj)


def regime(traj):
    up_first = traj[min(5, len(traj) - 1)] > traj[0]; up_end = traj[-1] > traj[0]
    if up_first and traj[-1] >= traj.max() - 1e-9: return 'rises'
    return 'rises-then-falls' if up_first else 'falls'


def test_unlikelihood_regimes():
    pi0 = [0.5, 0.3, 0.2]                 # boundaries (b + aB)/a = 1.5 and 11.5
    a = 1.0
    for ratio, expect in [(1.2, 'rises'), (1.8, 'rises-then-falls'), (11.0, 'rises-then-falls'), (12.5, 'falls')]:
        b = ratio * a - 0.5; aB = 0.5
        assert regime(ul_flow(pi0, a, b, aB)) == expect, ratio


# ---------------------------------------------------------------- H.1 linearised push and pull
def test_linearised_retention_two_requests():
    """Two requests; unlikelihood on request 1; KL-free CE retention to the base on request 1 and 2 (full) or 2 only.
    Frozen features. (13) matches gradient flow while log-changes are small."""
    K, P = 4, 12; rng = np.random.default_rng(0)
    Phi = [rng.normal(size=(K, P)) * 0.5, rng.normal(size=(K, P)) * 0.5]
    z0 = [rng.normal(size=K), rng.normal(size=K)]
    sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    pi0 = [sm(z) for z in z0]
    for retained in ([0, 1], [1]):
        lam, beta, dt, T = 1.0, 3.0, 1e-3, 0.1
        th = np.zeros(P)
        for _ in range(int(T / dt)):
            g = np.zeros(P)
            p = sm(z0[0] + Phi[0] @ th); u = -p.copy(); u[0] += 1.0; g += lam * Phi[0].T @ u
            for x in retained:
                p = sm(z0[x] + Phi[x] @ th); g += beta * Phi[x].T @ (p - pi0[x])
            th -= dt * g
        dlog_sim = np.log(sm(z0[0] + Phi[0] @ th)) - np.log(pi0[0])
        gS = Phi[0].T @ (np.eye(K)[0] - pi0[0]) * lam
        A = sum((Phi[x] - pi0[x] @ Phi[x]).T @ np.diag(pi0[x]) @ (Phi[x] - pi0[x] @ Phi[x]) for x in retained)
        om, U = np.linalg.eigh(beta * A); c = U.T @ gS
        coef = np.where(om > 1e-10, (1 - np.exp(-om * T)) / np.where(om > 1e-10, om, 1), T)
        th_lin = -U @ (c * coef)
        dlog_lin = (Phi[0] - pi0[0] @ Phi[0]) @ th_lin
        # Stage A finding: the relative error grows about linearly with the displacement: ~5% at max |dlog pi| ~ 0.1,
        # ~10% at 0.2, ~20-25% at 0.3 (notebook section 5.1). The spec's "a few percent up to 0.3" was too optimistic.
        assert np.max(np.abs(dlog_sim)) < 0.15
        dmax = np.max(np.abs(dlog_sim))       # error is second order: |err| < ~0.7 dmax^2 in these draws
        assert np.max(np.abs(dlog_lin - dlog_sim)) < 0.7 * dmax ** 2 + 1e-4, (retained, dlog_lin, dlog_sim)


# ---------------------------------------------------------------- I.1 adapter kernel, I.2 Adam first step
def test_adapter_kernel_and_adam_first_step():
    torch.manual_seed(1)
    Din, Dout, r = 7, 5, 3
    W0 = torch.randn(Dout, Din); Q = torch.randn(r, Din) / math.sqrt(Din); x = torch.randn(Din)
    P = torch.zeros(Dout, r, requires_grad=True)
    z = (W0 + P @ Q) @ x                                                          # route logits
    Gk = [torch.outer(torch.eye(Dout)[k], x) for k in range(Dout)]                # dz_k / dW
    Kad = torch.stack([torch.stack([torch.trace(Gk[k] @ Q.T @ Q @ Gk[j].T) for j in range(Dout)]) for k in range(Dout)])
    Phi = torch.stack([torch.autograd.grad(z[k], P, retain_graph=True)[0].reshape(-1) for k in range(Dout)])
    assert torch.allclose(Phi @ Phi.T, Kad)
    # Adam's first step (eq. 16) on a two-layer net
    net = mlp(); xx = torch.randn(6); params = list(net.parameters())
    z = net(xx); L = objective_loss(z, 'sft')
    v = torch.autograd.grad(L, z, retain_graph=True)[0]
    Phi = torch.stack([flat_grad(z[k], params) for k in range(4)])
    opt = torch.optim.Adam(params, lr=1e-5); opt.zero_grad(); L.backward(); opt.step()
    dz = net(xx).detach() - z.detach()
    g = Phi.T @ v; pred = -1e-5 * Phi @ (g / (g.abs() + 1e-8))
    assert torch.allclose(dz, pred, rtol=1e-2, atol=1e-10)


# ---------------------------------------------------------------- RL endpoints (section 6.1)
def test_rl_kl_endpoints():
    pi0 = np.array([0.4, 0.3, 0.2, 0.1]); r = np.array([-1.0, 0, 0, 0]); beta = 0.5
    tilt = pi0 * np.exp(r / beta); tilt /= tilt.sum()
    for codes, representable in [([({k}, 1.0) for k in range(4)], True), ([({0, 1}, 1.0), ({2}, 1.0), ({3}, 1.0)], False)]:
        cm = kn.CodeModel(pi0, codes); th = np.zeros(len(codes))
        for _ in range(40000):
            p = cm.pi(th); d = np.log(p / pi0)
            v = -p * (r - (p * r).sum()) + beta * p * (d - (p * d).sum())
            th -= 0.05 * cm.Phi.T @ v
        p = cm.pi(th)
        if representable:
            assert np.allclose(p, tilt, atol=1e-4)
        else:
            assert np.isclose(p[1] / p[0], pi0[1] / pi0[0], rtol=1e-6)               # ratio E:D frozen
            A = r - beta * np.log(p / pi0); A = A - (p * A).sum()
            for S, _ in cm.codes: assert abs((p[S] * A[S]).sum()) < 1e-5


# ---------------------------------------------------------------- module checks on the tiny LM
def test_tinylm_per_sample_grads_and_fisher():
    torch.set_default_dtype(torch.float32); torch.manual_seed(0)
    m = tl.TinyGPT(d=8, H=2); rng = np.random.RandomState(0)
    X = torch.tensor([tl.encode(['<ask>', 'FRUIT'], tl.response('explicit', rng, fruit='apple')) for _ in range(5)])
    Gm = kn.per_sample_grads(m, X, chunk=2)
    for i in range(5):
        m.zero_grad(); kn.resp_logprob(m, X[i:i + 1])[0].backward()
        g = torch.cat([p.grad.reshape(-1) for p in m.parameters()])
        assert torch.allclose(g, Gm[i], atol=1e-5)
    # Fisher samples: E[g g^T] equals the Gauss-Newton matrix of the summed token CE (App. K); check a quadratic form
    gen = torch.Generator().manual_seed(1); x = X[:1].repeat(4000, 1)
    Y, M = kn.fisher_targets(m, x, gen); F = kn.per_sample_grads(m, x, Y=Y, M=M, chunk=500)
    vdir = torch.randn(F.shape[1]); est = float(((F @ vdir) ** 2).mean())
    # exact: sum_t J_t^T (diag p - p p^T) J_t along vdir via forward-mode directional derivative of the logits
    params = {n: p.detach() for n, p in m.named_parameters()}
    tang, i = {}, 0
    for n, p in m.named_parameters(): tang[n] = vdir[i:i + p.numel()].reshape(p.shape); i += p.numel()
    from torch.func import functional_call
    eps = 1e-3                                       # directional derivative of the logits by central differences
    with torch.no_grad():
        lo = lambda s: functional_call(m, {n: params[n] + s * tang[n] for n in params}, (X[:1, :-1],))[0].double()
        logits, dl = lo(0.0), (lo(eps) - lo(-eps)) / (2 * eps)
    p = torch.softmax(logits, -1); mask = M[0].double()
    exact = float(((p * dl ** 2).sum(-1) - (p * dl).sum(-1) ** 2) @ mask)
    assert abs(est - exact) / exact < 0.08, (est, exact)
    torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------- App. L: projected Gauss-Newton and Galerkin solver
def test_gn_projected_and_galerkin():
    torch.set_default_dtype(torch.float32); torch.manual_seed(0)
    m = tl.TinyGPT(d=8, H=2); rng = np.random.RandomState(0)
    X = torch.tensor([tl.encode(['<ask>', 'FRUIT'], tl.response('explicit', rng, fruit='apple')) for _ in range(6)])
    Xr = tl.sample_corpus(5, rng)
    D = kn.per_sample_grads(m, X)
    H = kn.gn_projected(m, D, Xr, chunk_dirs=4, chunk_seqs=2)
    # reference: Hessian of the distillation loss at the base along each pair of directions, by finite differences
    from torch.func import functional_call
    params = {n: p.detach().double() for n, p in m.named_parameters()}; m.double()
    with torch.no_grad():
        logp0 = torch.log_softmax(m(Xr[:, :-1]), -1)
    M = (Xr[:, 1:] != tl.PAD).double()
    names = list(params); sizes = [params[n].numel() for n in names]
    def R(vec):
        p, i = {}, 0
        for n, k in zip(names, sizes): p[n] = params[n] + vec[i:i + k].reshape(params[n].shape); i += k
        lp = torch.log_softmax(functional_call(m, p, (Xr[:, :-1],)), -1)
        return ((logp0.exp() * (logp0 - lp)).sum(-1) * M).sum() / M.sum()
    Dd = D.double(); eps = 1e-3
    for i, j in [(0, 0), (1, 3), (2, 5)]:
        hij = (R(eps * (Dd[i] + Dd[j])) - R(eps * (Dd[i] - Dd[j])) - R(eps * (-Dd[i] + Dd[j])) + R(-eps * (Dd[i] + Dd[j]))) / (4 * eps ** 2)
        assert abs(float(hij) - H[i, j]) < 2e-2 * abs(H[i, i] * H[j, j]) ** 0.5, (i, j, float(hij), H[i, j])
    m.float()
    # Galerkin solver without retention equals the item-space solver
    G = (D @ D.T).double().numpy(); lp0 = np.zeros(6) - 2.0
    prob = kn.Problem(G, np.arange(4), np.array([0, 1, 2, 3]), np.array([4]), np.array([5]), lp0)
    a = kn.integrate(prob, 'dpo', 1.0, 1e-3, 50)[-1][1]
    b = kn.integrate_galerkin(prob, kn.Galerkin(G), 'dpo', 1.0, 1e-3, 50)[-1][1]
    assert np.allclose(a, b, atol=1e-8 * np.abs(a).max() + 1e-10)
    torch.set_default_dtype(torch.float64)
