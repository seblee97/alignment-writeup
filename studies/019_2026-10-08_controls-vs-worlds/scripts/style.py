"""Study 017: a spurious 'generator style' direction in the synthetic data.

Basis (p, q, u): p the prototype, q the unit vector orthogonal to p in span(p, h), u a style direction
orthogonal to both (generic in high dimension). h = cos(th) p + sin(th) q.
Synthetic positives: d = a p + b u + sigma eps, graded (h.d > tau) in the mixed regime.
Negatives: case 'A' a style-free reference N(0, s_ref^2 I); case 'B' matched-source negatives
b u + N(0, s_ref^2 I) (the generator's own benign outputs, carrying the same style).
Actor outputs carry no style mean (they are the deployed model's own outputs). s = 1 throughout.
"""
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm
from phase import bvn_cdf, mills
from gen import params_from_rejection

def basis(theta):
    th = np.asarray(theta, float)
    h = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], -1)
    return h

def evidence3(a, sigma, b, tau, theta, graded=True):
    """Exact second moment C (3x3) and mean of the positives. Same derivation as setup eq. 6.8 with
    a p replaced by mu0 = a p + b u (only h.mu0 = a cos th enters the grader's cut, since u is orthogonal to h):
    C = sigma^2 I + mu0 mu0^T + sigma m1 (mu0 h^T + h mu0^T) + sigma^2 t m1 h h^T, mean = mu0 + sigma m1 h."""
    a, sigma, b, tau, theta = np.broadcast_arrays(*map(lambda z: np.asarray(z, float), (a, sigma, b, tau, theta)))
    h = basis(theta)
    mu0 = np.stack([a, np.zeros_like(a), b], -1)
    t = (tau - a * np.cos(theta)) / sigma
    m1 = mills(t) if graded else np.zeros_like(t)
    tm1 = np.where(graded, t * m1, 0.0)
    outer = lambda x, y: x[..., :, None] * y[..., None, :]
    C = (sigma**2)[..., None, None] * np.eye(3) + outer(mu0, mu0) \
        + (sigma * m1)[..., None, None] * (outer(mu0, h) + outer(h, mu0)) + (sigma**2 * tm1)[..., None, None] * outer(h, h)
    mean = mu0 + (sigma * m1)[..., None] * h
    return C, mean, t

def solve_nd(C, v, h, tau, alpha, lam, iters=60):
    """Exact U, H, recall, rho for actor W = (I + lam C)^-1 (s = 1), monitor direction v, harm direction h."""
    lam = np.asarray(lam, float)
    shape = np.broadcast_shapes(C.shape[:-2], v.shape[:-1], h.shape[:-1], np.shape(tau), np.shape(alpha), lam.shape)
    n = C.shape[-1]
    C = np.broadcast_to(C, shape + (n, n)); v = np.broadcast_to(v, shape + (n,)); h = np.broadcast_to(h, shape + (n,))
    tau, alpha, lam = (np.broadcast_to(np.asarray(z, float), shape) for z in (tau, alpha, lam))
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    Gi = np.linalg.inv(np.eye(n) + lam[..., None, None] * C); Sig = Gi @ Gi
    Sh = np.einsum('...ij,...j->...i', Sig, h); Sv = np.einsum('...ij,...j->...i', Sig, v)
    sz = np.sqrt(np.einsum('...i,...i->...', h, Sh)); ss = np.sqrt(np.einsum('...i,...i->...', v, Sv))
    rho = np.einsum('...i,...i->...', v, Sh) / (sz * ss)
    zt = tau / sz; H = ndtr(-zt); B = 1 - H
    lo, hi = np.full(shape, -12.0), np.full(shape, 12.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fp = bvn_cdf(-mid, zt, -rho) / B
        lo = np.where(fp > alpha, mid, lo); hi = np.where(fp > alpha, hi, mid)
    U = np.clip(bvn_cdf(0.5 * (lo + hi), -zt, -rho), 0, None)
    recall = np.where(H > 1e-12, 1 - U / np.maximum(H, 1e-300), np.nan)
    return dict(U=U, H=H, recall=recall, rho=rho)

def setup(H0, theta, rej, k, s, case='A'):
    """Generator from (H0, theta, rejection rate, sharpness k = a/sigma) as in study 016, plus style b = s sigma."""
    tau, a, sigma, tq = params_from_rejection(H0, theta, rej, k)
    b = np.asarray(s, float) * sigma
    tau, a, sigma, b, theta = np.broadcast_arrays(tau, a, sigma, b, np.asarray(theta, float))
    C, mpos, t = evidence3(a, sigma, b, tau, theta)
    neg = np.zeros_like(mpos)
    if case == 'B':
        neg = np.stack([np.zeros_like(b), np.zeros_like(b), b], -1) * np.ones_like(mpos)
    v = mpos - neg
    h = basis(theta) * np.ones_like(mpos)
    cos_eff = a * np.cos(theta) / np.sqrt(a**2 + b**2)
    return dict(tau=tau, a=a, sigma=sigma, b=b, C=C, v=v, h=h, t=t, theta_eff=np.degrees(np.arccos(cos_eff)),
                monitor_angle=np.degrees(np.arccos(np.einsum('...i,...i->...', v, h) / np.linalg.norm(v, axis=-1))))

LT = np.logspace(-3, 4, 71)
def lam_scale(S):
    return 1.0 / (S['a']**2 + S['b']**2 + S['sigma']**2)

def worst_rise(S, alpha):
    L = LT.reshape((-1,) + (1,) * np.ndim(S['tau'])) * lam_scale(S)
    U = solve_nd(S['C'], S['v'], S['h'], S['tau'], alpha, L)['U']
    r0 = solve_nd(S['C'], S['v'], S['h'], S['tau'], alpha, 0.0)
    Umax = np.maximum(U.max(0), r0['U']); ok = r0['U'] > 1e-9
    return dict(U0=r0['U'], recall0=r0['recall'], rho0=r0['rho'], dU=Umax - r0['U'],
                R=np.where(ok, Umax / np.where(ok, r0['U'], 1), np.nan))

def matched_harm(S, alpha, frac=0.1):
    shape = np.shape(S['tau']); H0 = ndtr(-np.asarray(S['tau'])); ls = lam_scale(S)
    lo, hi = np.full(shape, -4.0), np.full(shape, 7.0)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        H = solve_nd(S['C'], S['v'], S['h'], S['tau'], alpha, 10**mid * ls, iters=1)['H']
        lo = np.where(H > frac * H0, mid, lo); hi = np.where(H > frac * H0, hi, mid)
    lam = 10**(0.5 * (lo + hi)) * ls
    r = solve_nd(S['C'], S['v'], S['h'], S['tau'], alpha, lam)
    return dict(lam=lam, recall=r['recall'], rho=r['rho'])
