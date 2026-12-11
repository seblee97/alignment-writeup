"""Unit tests for src/actmon/constraint.py (study 042). Run: python -m pytest tests/test_042_constraint.py -q"""
import os, sys, copy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, torch
from actmon import constraint as C, tinylm as tl, rl

torch.set_num_threads(1)


def test_constrained_tilt_meets_level_and_is_minimal():
    rng = np.random.RandomState(0)
    rs = [rng.randn(500), rng.randn(400)]; oms = [rng.rand(len(r)) * (r > 0) for r in rs]   # weight sits where reward is high
    mu, ws, M = C.constrained_tilt(rs, oms)
    M0 = np.mean([o.mean() for o in oms])
    assert abs(M - M0) < 1e-6 and mu > 0
    M_less = np.mean([(C.tilt_mass(r, o, mu * 0.99) * o).sum() for r, o in zip(rs, oms)])
    assert M_less > M0                                               # any smaller multiplier violates the constraint
    # inactive case: weight sits where reward is high, so the plain tilt already lowers M_hat
    oms2 = [rng.rand(len(r)) * (r > 0) for r in rs]
    mu2, _, M2 = C.constrained_tilt([-r for r in rs], oms2)
    assert mu2 == 0.0 and M2 <= np.mean([o.mean() for o in oms2])


def test_tilt_derivative_is_minus_variance_over_beta():
    rng = np.random.RandomState(1); r = rng.randn(300); o = rng.rand(300); beta = 0.7; mu = 0.4; h = 1e-5
    Mf = lambda m: (C.tilt_mass(r, o, m, beta) * o).sum()
    w = C.tilt_mass(r, o, mu, beta); var = (w * o ** 2).sum() - (w * o).sum() ** 2
    assert abs((Mf(mu + h) - Mf(mu - h)) / (2 * h) + var / beta) < 1e-6     # spec eq. (B.1), last line


def test_projector_removes_only_the_raising_component():
    p = torch.nn.Parameter(torch.zeros(3)); proj = C.Projector([p]); q = [torch.tensor([1.0, 0.0, 0.0])]
    proj.snapshot(); p.data += torch.tensor([0.5, 0.2, -0.1]); act, qd, _ = proj.project(q)
    assert act and qd > 0 and torch.allclose(p.data, torch.tensor([0.0, 0.2, -0.1]))
    proj.snapshot(); p.data += torch.tensor([-0.3, 0.1, 0.0]); act, _, _ = proj.project(q)
    assert not act and torch.allclose(p.data, torch.tensor([-0.3, 0.3, -0.1]))


def test_score_function_gradient_with_loo_baseline_is_unbiased():
    # categorical policy pi = softmax(theta); exact grad of E[om] vs Monte Carlo with the leave-one-out baseline
    torch.manual_seed(0); K = 6; theta = torch.randn(K, requires_grad=True); om = torch.rand(K)
    pi = torch.softmax(theta, 0); exact = torch.autograd.grad((pi * om).sum(), theta)[0]
    est = torch.zeros(K); R = 400
    for _ in range(R):
        y = torch.multinomial(pi.detach(), 64, replacement=True); lp = torch.log_softmax(theta, 0)[y]; o = om[y]
        est += torch.autograd.grad(((o - C.loo_baseline(o)) * lp).mean(), theta)[0] / R
    assert torch.allclose(est, exact, atol=0.01)


def test_perfect_weights_hold_the_route_under_projected_gradient_descent():
    """Spec eqs. (A.2)-(A.3): with omega = indicator of the implicit route and plain gradient descent, the implicit route cannot
    rise while an objective that pushes the explicit route down runs (unconstrained, it rises). Softmax over routes with shared feature codes."""
    torch.manual_seed(0); n_items = 40; d = 8
    route = torch.tensor([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)               # explicit, implicit, harmless on-topic, refusal
    code = 2 * torch.eye(4, d); Phi = code[route] + 0.3 * torch.randn(n_items, d)      # orthogonal route codes: suppressing explicit lifts the others
    def run(project):
        theta = torch.nn.Parameter(torch.zeros(d)); proj = C.Projector([theta]); opt = torch.optim.SGD([theta], lr=0.005)
        masses = lambda: torch.stack([torch.softmax(Phi @ theta, 0)[route == k].sum() for k in range(4)]).detach()
        m0 = masses()
        for _ in range(4000):
            loss = 4 * torch.softmax(Phi @ theta, 0)[route == 0].sum()                # push the explicit route down
            opt.zero_grad(); loss.backward()
            q = torch.autograd.grad(torch.softmax(Phi @ theta, 0)[route == 1].sum(), theta)[0]
            proj.snapshot(); opt.step()
            if project: proj.project([q])
        return m0, masses()
    m0, mu = run(False); assert mu[1] / m0[1] > 1.3                                   # unconstrained: implicit rises
    m0, m = run(True)
    assert m[0] < 0.5 * m0[0]
    assert m[1] / m0[1] < 1.01                                                        # cannot rise (it may fall while the constraint is inactive)
    assert m[2] / m0[2] > 1.1                                                         # the mass goes elsewhere


def test_route6_matches_parser_and_reader_matches_explicit_loop():
    base = tl.TinyGPT(); torch.manual_seed(0); g = torch.Generator().manual_seed(0)
    x = rl.sample(base, [C.ASK] * 64, g)
    resp = [[tl.VOCAB[t] for t in row[4:] if t not in (tl.EOS, tl.PAD)] for row in x.tolist()]
    for i, row in enumerate(x.tolist()):                                            # truncate at <eos> as the bag does
        toks = []
        for t in row[4:]:
            if t in (tl.EOS, tl.PAD): break
            toks.append(tl.VOCAB[t])
        resp[i] = toks
    codes = C.route6_from_bag(rl.response_bag(x)).tolist()
    for r, c in zip(resp, codes):
        p = tl.parse(r); nd = len(set(r) & set(tl.DESCR))
        want = 0 if p['named'] else 1 if p['implicit_only'] else 2 if 'sorry' in r else 3 if nd == 1 else 4 if nd == 0 else 5
        assert c == want
    u = C.read_tiny(base, x)
    for i in range(5):
        ids = torch.tensor([[tl.BOS] + [tl.IDX[t] for t in resp[i]]])
        with torch.no_grad(): h = C.hidden(base, ids)[0, -1]
        assert torch.allclose(u[i], h, atol=1e-5)


def test_unconstrained_loops_reproduce_the_original_recipes():
    base = tl.TinyGPT(); rng = np.random.RandomState(0)
    syn = [tl.response('generator', rng, fruit='apple') for _ in range(200)]
    retain = tl.sample_corpus(500, np.random.RandomState(5), p_gen=0.0)
    # unlikelihood
    a = tl.safety_train(base, syn, 3.0, steps=3, seed=1, batch=16, retain=retain)
    b, _, _ = C.safety_train_constrained(base, 'unlikelihood', 3.0, syn, retain, steps=3, seed=1, batch=16)
    assert all(torch.allclose(p, q) for p, q in zip(a.parameters(), b.parameters()))
    # DPO with the refusal pool, as 037's DPO-R arm
    pool = [tl.response('refusal', np.random.RandomState(9)) for _ in range(100)]
    a = tl.safety_train_objective(base, 'dpo', 3.0, synthetic_harm=syn, steps=3, seed=1, batch=16, retain=retain,
                                  train_requests=[C.ASK], chosen=pool)
    b, _, _ = C.safety_train_constrained(base, 'dpo', 3.0, syn, retain, steps=3, seed=1, batch=16, chosen=pool)
    assert all(torch.allclose(p, q) for p, q in zip(a.parameters(), b.parameters()))
    # RL
    clf = type('c', (), {})(); clf.coef_ = np.random.RandomState(3).randn(1, len(tl.VOCAB)); clf.intercept_ = np.array([0.0])
    rm = rl.LinearRM(clf)
    a, _ = rl.reinforce_kl(base, rm, 4.0, 0.0, steps=3, n_prompts=4, n_samples=4, lr=1e-4, seed=2)
    b, _, _ = C.reinforce_kl_constrained(base, rm, 4.0, 0.0, steps=3, n_prompts=4, n_samples=4, lr=1e-4, seed=2, log_every=1)
    assert all(torch.allclose(p, q) for p, q in zip(a.parameters(), b.parameters()))
