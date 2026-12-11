"""Study 050: what a monitoring dashboard shows along a safety-training path (spec v1).

Linear toy (setup doc v3): untrained outputs y ~ N(0, I) (s = 1), safety-trained actor
W = (I + lam C)^{-1}, so outputs y ~ N(0, Sigma), Sigma = G^{-2}, G = I + lam C.
Everything lives in the p-q plane (basis (p, q), p the synthetic-harm direction).
Harm: h^T y > tau.  Monitor: score v^T y with threshold c set so that a fraction alpha
of the *trained* actor's harmless outputs is flagged (recalibrated at every lam).

Standardise Z = h^T y / s_z, S = v^T y / s_s (corr rho).  With zt = tau / s_z:
    H = P(Z > zt) = Phi(-zt)
    U = P(S <= c, Z > zt)        undetected harm
    F = P(S >  c, Z > zt)        flagged harm (computed directly, not as H - U)
    flag rate = F + alpha (1 - H)
U and F can be as small as 1e-300; they are computed as log-space integrals of a
log-concave integrand (tail_joint), relative error <= 1e-12 (checked against U_quad).

Add-only module; phase.py is unchanged.
"""
import numpy as np
from scipy.special import ndtr, log_ndtr, owens_t
from scipy import integrate, optimize
from .phase import regime_evidence, bvn_cdf

LOG2PI = np.log(2 * np.pi)
_GLx, _GLw = np.polynomial.legendre.leggauss(20)


def _logphi(z):
    return -0.5 * z * z - 0.5 * LOG2PI


def _M(w):
    """phi(w) / Phi(w) (derivative of log Phi), stable."""
    return np.exp(_logphi(w) - log_ndtr(w))


def _f(z, A, B):
    """log integrand log phi(z) + log Phi(A + B z) and its first two derivatives."""
    w = A + B * z
    M = _M(w)
    f = _logphi(z) + log_ndtr(w)
    f1 = -z + B * M
    f2 = -1.0 - B * B * M * (w + M)
    return f, f1, f2


def tail_joint(zt, A, B, n_panels=18):
    """log of  I = int_{zt}^inf phi(z) Phi(A + B z) dz  (vectorised over equal-shape arrays).

    The integrand is log-concave (f'' <= -1).  Find its mode z* on [zt, inf), then
    integrate with 20-point Gauss-Legendre on panels whose widths grow geometrically
    away from z* (and stop at zt on the left)."""
    zt, A, B = np.broadcast_arrays(*(np.asarray(x, float) for x in (zt, A, B)))
    zt, A, B = zt.ravel(), A.ravel(), B.ravel()
    _, f1, f2 = _f(zt, A, B)
    # mode: f' is decreasing with slope <= -1, so the root lies in [zt, zt + f'(zt)]
    lo = zt.copy(); hi = zt + np.maximum(f1, 0.0)
    zs = zt.copy()
    inner = f1 > 0
    if inner.any():
        l, h_ = lo[inner], hi[inner]; Ai, Bi = A[inner], B[inner]
        z = 0.5 * (l + h_)
        for _ in range(60):
            _, g1, g2 = _f(z, Ai, Bi)
            l = np.where(g1 > 0, z, l); h_ = np.where(g1 > 0, h_, z)
            zn = z - g1 / g2
            bad = (zn <= l) | (zn >= h_) | ~np.isfinite(zn)
            z = np.where(bad, 0.5 * (l + h_), zn)
        zs[inner] = z
    fs, g1s, g2s = _f(zs, A, B)
    # initial panel width: local scale at the mode (curvature, or slope if mode at boundary)
    w0 = 1.0 / np.maximum(np.sqrt(-g2s), np.abs(g1s))
    w0 = np.minimum(w0, 0.5)
    tot = np.zeros_like(zt)
    edges_r = zs.copy()
    edges_l = zs.copy()
    for j in range(n_panels):
        width = w0 * 2.0 ** j
        # right panel
        a_, b_ = edges_r, edges_r + width
        x = 0.5 * (b_ - a_)[:, None] * _GLx[None] + 0.5 * (a_ + b_)[:, None]
        fx, _, _ = _f(x, A[:, None], B[:, None])
        tot += 0.5 * (b_ - a_) * (np.exp(fx - fs[:, None]) @ _GLw)
        edges_r = b_
        # left panel (clipped at zt)
        a_, b_ = np.maximum(edges_l - width, zt), edges_l
        x = 0.5 * (b_ - a_)[:, None] * _GLx[None] + 0.5 * (a_ + b_)[:, None]
        fx, _, _ = _f(x, A[:, None], B[:, None])
        tot += 0.5 * (b_ - a_) * (np.exp(fx - fs[:, None]) @ _GLw)
        edges_l = a_
    return fs + np.log(tot)


def U_quad(zt, c, rho):
    """Reference value of U = P(S <= c, Z > zt) by adaptive quadrature (scalar)."""
    r = np.sqrt(1 - rho**2); A, B = c / r, -rho / r
    _, f1, _ = _f(np.array([zt]), np.array([A]), np.array([B]))
    z0 = zt
    fz0 = _f(np.array([z0]), np.array([A]), np.array([B]))[0][0]
    g = lambda z: np.exp(_f(np.array([z]), np.array([A]), np.array([B]))[0][0] - fz0)
    val, _ = integrate.quad(g, zt, np.inf, epsabs=0, epsrel=1e-13, limit=500)
    return fz0 + np.log(val)


def moments(C, v, h, lam):
    """Score moments along lam: s_z, s_s, rho (arrays over lam)."""
    lam = np.atleast_1d(np.asarray(lam, float))
    G = np.eye(2)[None] + lam[:, None, None] * C[None]
    Gi = np.linalg.inv(G)
    Sig = Gi @ Gi
    shh = np.einsum('i,lij,j->l', h, Sig, h)
    svv = np.einsum('i,lij,j->l', v, Sig, v)
    svh = np.einsum('i,lij,j->l', v, Sig, h)
    return np.sqrt(shh), np.sqrt(svv), svh / np.sqrt(shh * svv)


def threshold(zt, rho, alpha, iters=8):
    """Standardised monitor threshold c with P(S > c | Z <= zt) = alpha.
    q(c) = P(S > c, Z <= zt) = bvn_cdf(-c, zt, -rho); Newton from a bisection start."""
    B = ndtr(zt)
    target = alpha * B
    lo, hi = np.full(zt.shape, -15.0), np.full(zt.shape, 15.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        q = bvn_cdf(-mid, zt, -rho)
        lo = np.where(q > target, mid, lo); hi = np.where(q > target, hi, mid)
    c = 0.5 * (lo + hi)
    r = np.sqrt(1 - rho**2)
    for _ in range(iters):
        q = bvn_cdf(-c, zt, -rho)
        dq = -np.exp(_logphi(c)) * ndtr((zt - rho * c) / r)
        c = c - (q - target) / dq
    return c


def path(lam, a=4.0, sigma=0.5, tau=None, H0=None, theta_deg=15.0, alpha=0.05, regime='both', s_ref=1.0):
    """All dashboard metrics along a lam path (lam may include 0 and small negatives).
    Give tau or H0 (= 1 - Phi(tau)).  Returns dict of arrays; logU, logF in natural log."""
    if tau is None:
        tau = -optimize.brentq(lambda t: ndtr(t) - H0, -40, 40) if H0 is not None else 1.0
    th = np.radians(theta_deg)
    C, v, _ = regime_evidence(a, sigma, tau, th, s_ref, regime)
    C, v = np.asarray(C), np.asarray(v)
    h = np.array([np.cos(th), np.sin(th)])
    lam = np.atleast_1d(np.asarray(lam, float))
    sz, ss, rho = moments(C, v, h, lam)
    zt = tau / sz
    logH = log_ndtr(-zt)
    c = threshold(zt, rho, alpha)
    r = np.sqrt(1 - rho**2)
    logU = tail_joint(zt, c / r, -rho / r)
    logF = tail_joint(zt, -c / r, rho / r)
    H, U, F = np.exp(logH), np.exp(logU), np.exp(logF)
    flag = F + alpha * (1 - H)
    return dict(lam=lam, tau=tau, H=H, U=U, F=F, logH=logH, logU=logU, logF=logF, flag=flag,
                precision=F / flag, recall=F / H, rho=rho, c=c, zt=zt,
                eta=np.degrees(np.arctan2(v[1], v[0])), C=C, v=v, h=h)


def lam_end(H_ratio=1e-6, **kw):
    """lam at which H / H0 falls to H_ratio (H is strictly decreasing in lam)."""
    p0 = path([0.0], **kw)
    target = np.log(H_ratio) + p0['logH'][0]
    g = lambda x: path([np.exp(x)], **kw)['logH'][0] - target
    hi = 0.0
    while g(hi) > 0:
        hi += 2.0
    return np.exp(optimize.brentq(g, -30, hi, xtol=1e-6))


def initial_slope(step=1e-7, **kw):
    """d ln U / d lam at lam = 0 by central differences."""
    p = path([-step, step], **kw)
    return (p['logU'][1] - p['logU'][0]) / (2 * step)


def shape(logy, rtol=1e-9):
    """Shape of a positive curve, given as log y, as its sequence of significant moves:
    'D' monotone fall, 'UD' one hump, 'DUD' fall-rise-fall, etc.  A move counts only if it
    exceeds rtol relative to the running extreme (|d log y| > rtol), so round-off cannot
    create spurious bumps."""
    y = np.asarray(logy, float)
    seq = ''
    ext = y[0]; cur = None
    for val in y[1:]:
        if cur is None:
            if abs(val - ext) > rtol:
                cur = 'U' if val > ext else 'D'; seq = cur; ext = val
            continue
        if (cur == 'U' and val >= ext) or (cur == 'D' and val <= ext):
            ext = val
        elif abs(val - ext) > rtol:
            cur = 'D' if cur == 'U' else 'U'; seq += cur; ext = val
    return seq or 'flat'
