"""Study 016: realistic generators.

Adds to phase.py (study 014/015 solver):
  * params_from_rejection: reparametrise the generator by its observable grader
    rejection rate and its sharpness k = a / sigma, at fixed base harm rate H0.
  * a Student-t (heavy-tailed) generator, written as a Gaussian scale mixture,
    whose accepted-evidence moments are computed by quadrature over the scale.
  * solve_Cv: the exact U / recall / rho solver for an arbitrary in-plane
    evidence second moment C and monitor direction v.
All quantities live in the p-q plane, basis (p, q); deployment scale s = 1.
"""
import numpy as np
from scipy.special import ndtr, log_ndtr
from scipy.stats import norm, t as student_t, chi2
from phase import bvn_cdf, evidence_C, _logphi

def tdist_scale(nu):
    """Factor making a Student-t_nu variable unit-variance."""
    return np.sqrt((nu - 2) / nu) if np.isfinite(nu) else 1.0

def grader_quantile(rej, nu=np.inf):
    """t' with P(e <= t') = rej for the generator noise's h-component e (unit variance)."""
    if not np.isfinite(nu):
        return norm.ppf(rej)
    return tdist_scale(nu) * student_t.ppf(rej, nu)

def params_from_rejection(H0, theta, rej, k, nu=np.inf):
    """tau, a, sigma such that: base harm rate is H0 (s = 1), a / sigma = k, and the
    grader rejects a fraction rej of the generator's raw output.
    From (tau - a cos th) / sigma = t' and a = k sigma:  sigma = tau / (t' + k cos th).
    Returns nan where infeasible (t' + k cos th <= 0)."""
    H0, theta, rej, k = np.broadcast_arrays(*map(lambda z: np.asarray(z, float), (H0, theta, rej, k)))
    tau = norm.isf(H0)
    tq = grader_quantile(rej, nu)
    den = tq + k * np.cos(theta)
    sigma = np.where(den > 0, tau / np.where(den > 0, den, 1), np.nan)
    return tau, k * sigma, sigma, tq

def _zeta_nodes(nu, n=4000):
    """Quadrature nodes for the scale zeta of a unit-variance multivariate t_nu:
    eps = zeta * w, w ~ N(0, I), zeta^2 = (nu - 2) / chi2_nu. Equal-weight quantile midpoints."""
    u = (np.arange(n) + 0.5) / n
    return np.sqrt((nu - 2) / chi2.ppf(u, nu))

def evidence_moments(a, sigma, tau, theta, regime='mixed', nu=np.inf, n=4000):
    """In-plane second moment C and mean of the positives for a Gaussian (nu = inf)
    or Student-t_nu generator d = a p + sigma eps, graded (h.d > tau) unless regime
    is 'unfiltered'. Student-t: average the Gaussian results over the scale zeta,
    weighted by the acceptance probability (Bayes' rule for a mixture)."""
    a, sigma, tau, theta = np.broadcast_arrays(*map(lambda z: np.asarray(z, float), (a, sigma, tau, theta)))
    if regime == 'unfiltered':
        s2 = sigma**2      # unit-variance noise in every case
        C = np.zeros(a.shape + (2, 2)); C[..., 0, 0] = s2 + a**2; C[..., 1, 1] = s2
        return C, np.stack([a, np.zeros_like(a)], -1)
    if not np.isfinite(nu):
        C, mean, _ = evidence_C(a, sigma, tau, theta)
        return C, mean
    z = _zeta_nodes(nu, n).reshape((-1,) + (1,) * a.ndim)
    Cz, mz, tz = evidence_C(a, sigma * z, tau, theta)
    w = ndtr(-tz)                                    # acceptance probability given zeta
    W = w.sum(0)
    C = (w[..., None, None] * Cz).sum(0) / W[..., None, None]
    mean = (w[..., None] * mz).sum(0) / W[..., None]
    return C, mean

def ref_mean(tau, theta, s_ref, graded):
    """Mean of the reference N(0, s_ref^2 I) in the plane; graded keeps h.z <= tau
    (setup doc eq. 8.8): -s_ref phi(c)/Phi(c) h with c = tau / s_ref."""
    tau, theta, s_ref = np.broadcast_arrays(*map(lambda z: np.asarray(z, float), (tau, theta, s_ref)))
    h = np.stack([np.cos(theta), np.sin(theta)], -1)
    if not graded:
        return np.zeros_like(h)
    c = tau / s_ref
    return -(s_ref * np.exp(_logphi(c) - log_ndtr(c)))[..., None] * h

def solve_Cv(C, v, tau, theta, alpha, lam, iters=60):
    """Exact U, H, recall, rho for actor W = (I + lam C)^-1 (s = 1) and linear monitor v,
    threshold at false-positive rate alpha on harmless outputs. Broadcasts; C (...,2,2), v (...,2)."""
    lam = np.asarray(lam, float)
    shape = np.broadcast_shapes(C.shape[:-2], v.shape[:-1], np.shape(tau), np.shape(theta), np.shape(alpha), lam.shape)
    C = np.broadcast_to(C, shape + (2, 2)); v = np.broadcast_to(v, shape + (2,))
    tau, theta, alpha, lam = (np.broadcast_to(np.asarray(z, float), shape) for z in (tau, theta, alpha, lam))
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    G = np.eye(2) + lam[..., None, None] * C
    Gi = np.linalg.inv(G); Sig = Gi @ Gi
    h = np.stack([np.cos(theta), np.sin(theta)], -1)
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

def setup(H0, theta, rej, k, nu=np.inf, regime='mixed', Href=None):
    """Everything needed to call solve_Cv for one generator: returns tau, C, v, a, sigma, eta (deg)."""
    tau, a, sigma, tq = params_from_rejection(H0, theta, rej, k, nu)
    C, mpos = evidence_moments(a, sigma, tau, theta, regime, nu)
    Href = H0 if Href is None else Href
    s_ref = tau / norm.isf(Href)
    v = mpos - ref_mean(tau, theta, s_ref, regime == 'both')
    eta = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    return dict(tau=tau, C=C, v=v, a=a, sigma=sigma, eta=eta, tq=tq)

LAMS = np.logspace(-3, 3, 61)      # absolute grid (studies 014/015)
LT = np.logspace(-3, 4, 71)        # grid in units of the evidence scale: lambda * (a^2 + sigma^2)

def lam_scale(S):
    """1 / (a^2 + sigma^2): safety strength enters through lambda times the evidence scale, so grids are
    set relative to it. Matters near the feasibility edge, where a and sigma grow without bound."""
    return 1.0 / (S['a']**2 + S['sigma']**2)

def lambda_curve(S, theta, alpha, lt=LT):
    L = lt.reshape((-1,) + (1,) * S['tau'].ndim) * lam_scale(S)[None]
    return solve_Cv(S['C'][None], S['v'][None], S['tau'][None], np.broadcast_to(theta, S['tau'].shape)[None], alpha, L)

def worst_rise(S, theta, alpha):
    r = lambda_curve(S, theta, alpha)
    U = r['U']
    r0 = solve_Cv(S['C'], S['v'], S['tau'], theta, alpha, 0.0)
    U0 = r0['U']
    Umax = np.maximum(U.max(0), U0)
    ok = U0 > 1e-9
    return dict(U0=U0, recall0=r0['recall'], dU=Umax - U0, R=np.where(ok, Umax / np.where(ok, U0, 1), np.nan))

def matched_harm(S, theta, alpha, frac=0.1):
    """lambda at which H = frac * H0 (bisection in log lambda) and recall, rho there."""
    th = np.broadcast_to(np.asarray(theta, float), S['tau'].shape)
    H0 = ndtr(-S['tau'])
    ls = lam_scale(S)
    lo, hi = np.full(th.shape, -4.0), np.full(th.shape, 7.0)     # log10 of lambda * (a^2 + sigma^2)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        H = solve_Cv(S['C'], S['v'], S['tau'], th, alpha, 10**mid * ls, iters=1)['H']
        lo = np.where(H > frac * H0, mid, lo); hi = np.where(H > frac * H0, hi, mid)
    lam = 10**(0.5 * (lo + hi)) * ls
    r = solve_Cv(S['C'], S['v'], S['tau'], th, alpha, lam)
    return dict(lam=lam, recall=r['recall'], rho=r['rho'])
