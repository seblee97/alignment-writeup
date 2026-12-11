"""Study 043, Stage A: the Adam / sign-descent theory (spec item D10) against exact numerics on constructed models.

Run:  python -m pytest -q tests/test_adam_theory.py
Each test names the 043 notebook equation / appendix it checks.
"""
import math
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------- shared-code model in coordinate space
class CoordCodes:
    """Routes k with logits z_k = z0_k + sum_{S ni k} a_S * sum_{c in C_S} theta_c: code S owns n_S weight coordinates,
    each with loading a_S. Energy e_S = n_S a_S^2 (what gradient descent sees); width w_S = n_S a_S (what sign descent
    sees). 043 eq. (2.1)."""
    def __init__(self, pi0, codes):
        self.z0 = np.log(np.asarray(pi0, float)); K = len(pi0)
        cols = []
        for S, n, a in codes:
            for _ in range(n):
                col = np.zeros(K); col[list(S)] = a; cols.append(col)
        self.Phi = np.array(cols).T                     # (K, P)
        self.codes = codes

    def pi(self, th):
        z = self.z0 + self.Phi @ th; z = z - z.max(); p = np.exp(z); return p / p.sum()


def push(p, obj, E=0, R=3, beta_D=0.5, kappa=1.0, margin=0.0):
    """dL/dz for one request (043 eq. 1.3 = 041 section 4)."""
    if obj == 'sft': v = p.copy(); v[R] -= 1; return v
    if obj == 'ul': v = -p.copy(); v[E] += 1; return v
    if obj == 'rl': v = kappa * p * ((np.arange(len(p)) == E) - p[E]); return v
    if obj == 'dpo':
        w = beta_D * (1 - 1 / (1 + np.exp(-margin))); v = np.zeros(len(p)); v[E] += w; v[R] -= w; return v


def sign_rule_scores(codes, obj, K=4, E=0, R=3):
    """c_k = sum_{S ni k} w_S s_S with s_S the constant sign of the code's push (043 eq. 3.3)."""
    c = np.zeros(K)
    for S, n, a in codes:
        if obj == 'sft': s = -1.0 if R in S else 1.0
        elif obj in ('ul', 'rl'): s = 1.0 if E in S else -1.0
        elif obj == 'dpo': s = float((E in S) - (R in S))
        for k in S: c[k] += n * a * s
    return c


CODES = [({0, 1}, 6, 0.30), ({0}, 3, 0.20), ({1}, 4, 0.25), ({2}, 2, 0.40), ({3}, 5, 0.15)]   # E, D, B, R = 0, 1, 2, 3
PI0 = [0.45, 0.25, 0.10, 0.20]


# ---------------------------------------------------------------- eq. (1.4): preconditioned master equation, one step
def test_preconditioned_master_equation():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(5, 12), torch.nn.Tanh(), torch.nn.Linear(12, 4)); x = torch.randn(5)
    params = list(net.parameters()); z = net(x)
    L = -torch.log_softmax(z, -1)[3]
    u = torch.autograd.grad(L, z, retain_graph=True)[0]
    Phi = torch.stack([torch.cat([g.reshape(-1) for g in torch.autograd.grad(z[k], params, retain_graph=True)]) for k in range(4)])
    Pdiag = torch.rand(Phi.shape[1]) + 0.1; eta = 1e-6
    g = Phi.T @ u
    with torch.no_grad():
        i = 0
        for p in params: n = p.numel(); p -= eta * (Pdiag[i:i + n] * g[i:i + n]).reshape(p.shape); i += n
        dz = net(x) - z
    assert torch.allclose(dz, -eta * Phi @ (Pdiag * (Phi.T @ u)), rtol=1e-3)


# ---------------------------------------------------------------- eq. (3.3): sign descent on codes is a fixed-direction tilt
def test_sign_descent_is_fixed_direction_tilt():
    cm = CoordCodes(PI0, CODES); eta, T = 1e-3, 2000
    for obj in ('sft', 'ul', 'rl', 'dpo'):
        th = np.zeros(cm.Phi.shape[1])
        for _ in range(T):
            th -= eta * np.sign(cm.Phi.T @ push(cm.pi(th), obj))
        c = sign_rule_scores(CODES, obj)
        z_pred = cm.z0 - eta * T * c; p_pred = np.exp(z_pred - z_pred.max()); p_pred /= p_pred.sum()
        assert np.allclose(cm.pi(th), p_pred, atol=1e-9), obj


def test_rl_equals_ul_under_sign_descent():
    cm = CoordCodes(PI0, CODES); out = {}
    for obj in ('ul', 'rl'):
        th = np.zeros(cm.Phi.shape[1])
        for _ in range(1500): th -= 1e-3 * np.sign(cm.Phi.T @ push(cm.pi(th), obj))
        out[obj] = cm.pi(th)
    assert np.allclose(out['ul'], out['rl'])


# ---------------------------------------------------------------- eq. (3.5): transfer ratio, GD vs sign descent, DPO
def test_transfer_ratio_gd_vs_sign():
    E, D, B = 0, 1, 2
    eH, eE = 6 * 0.30 ** 2, 3 * 0.20 ** 2; wH, wE = 6 * 0.30, 3 * 0.20
    cm = CoordCodes(PI0, CODES)
    for rule, expect in (('gd', eH / (eH + eE)), ('sign', wH / (wH + wE))):
        th = np.zeros(cm.Phi.shape[1]); l0 = np.log(cm.pi(th))
        for _ in range(300):
            g = cm.Phi.T @ push(cm.pi(th), 'dpo', margin=0.0)
            th -= (1e-2 * g if rule == 'gd' else 1e-3 * np.sign(g))
        l = np.log(cm.pi(th)) - l0
        assert np.isclose((l[D] - l[B]) / (l[E] - l[B]), expect, rtol=1e-6), rule


# ---------------------------------------------------------------- eq. (2.4): quasi-static Adam follows the sign-descent path
def test_adam_follows_sign_path_when_push_decays_by_a_common_factor():
    """DPO on frozen codes: every coordinate's gradient is w(t) times a constant, so Adam's update is sign(g) times a
    factor common to all coordinates, and its path (route masses parametrised by m_E) equals sign descent's."""
    cm = CoordCodes(PI0, CODES); paths = {}
    for rule in ('sign', 'adam'):
        th = np.zeros(cm.Phi.shape[1]); m = np.zeros_like(th); v2 = np.zeros_like(th); l0 = np.log(cm.pi(th)); path = []
        dz0 = np.zeros(4)
        for n in range(1, 4001):
            p = cm.pi(th); dz = cm.Phi @ th
            margin = 2.0 * ((dz[3] - dz[0]))                       # DPO margin grows as R gains on E
            g = cm.Phi.T @ push(p, 'dpo', margin=margin)
            if rule == 'sign': th -= 1e-3 * np.sign(g)
            else:
                m = 0.9 * m + 0.1 * g; v2 = 0.999 * v2 + 0.001 * g * g
                th -= 1e-3 * (m / (1 - 0.9 ** n)) / (np.sqrt(v2 / (1 - 0.999 ** n)) + 1e-12)
            path.append(np.log(cm.pi(th)) - l0)
        paths[rule] = np.array(path)
    # compare log m_D at matched log m_E
    for target in (-0.3, -1.0, -1.6):
        vals = []
        for rule in ('sign', 'adam'):
            P = paths[rule]; i = np.where(P[:, 0] <= target)[0][0]; vals.append(P[i, 1])
        assert abs(vals[0] - vals[1]) < 0.02, (target, vals)


# ---------------------------------------------------------------- eq. (2.6): gradient noise turns sign into signal-to-noise
def test_noisy_adam_mean_update_is_snr_weighted():
    rng = np.random.default_rng(0); g = np.array([1.0, 1.0, 0.2, 0.2]); sig = np.array([0.1, 2.0, 0.1, 2.0])
    m = np.zeros(4); v2 = np.zeros(4); ups = []
    for n in range(1, 20001):
        gt = g + sig * rng.standard_normal(4)
        m = 0.9 * m + 0.1 * gt; v2 = 0.999 * v2 + 0.001 * gt * gt
        if n > 5000: ups.append((m / (1 - 0.9 ** n)) / np.sqrt(v2 / (1 - 0.999 ** n)))
    mean_up = np.mean(ups, 0); pred = g / np.sqrt(g ** 2 + sig ** 2)
    assert np.allclose(mean_up, pred, rtol=0.15, atol=0.02), (mean_up, pred)
