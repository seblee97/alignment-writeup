"""Exact phase-diagram solver for the linear monitoring toy model (spec v1).

Everything is reduced to the p-q plane (see SETUP / setup doc section 9) and
computed in closed form with bivariate normal probabilities.  Units: s = 1
(the task scale), which is without loss of generality (scale invariance).
"""
import numpy as np
from scipy.special import owens_t, ndtr, log_ndtr

def _logphi(t):
    return -0.5 * t**2 - 0.5 * np.log(2 * np.pi)

def mills(t):
    """Inverse Mills ratio m1(t) = phi(t) / (1 - Phi(t)), stable for all t."""
    return np.exp(_logphi(t) - log_ndtr(-t))

def bvn_cdf(x, y, rho):
    """P(X <= x, Y <= y) for standard bivariate normal with correlation rho.
    Owen's T formulation; vectorised."""
    x, y, rho = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(rho, float))
    rho = np.clip(rho, -1 + 1e-9, 1 - 1e-9)
    eps = 1e-12
    xs = np.where(np.abs(x) < eps, eps, x)
    ys = np.where(np.abs(y) < eps, eps, y)
    sq = np.sqrt(1 - rho**2)
    ax = (ys - rho * xs) / (xs * sq)
    ay = (xs - rho * ys) / (ys * sq)
    beta = np.where(xs * ys > 0, 0.0, 0.5)
    return 0.5 * ndtr(xs) + 0.5 * ndtr(ys) - owens_t(xs, ax) - owens_t(ys, ay) - beta

def evidence_C(a, sigma, tau, theta):
    """Exact evidence second moment C (eq. 6.8 of the setup doc) restricted to
    the p-q plane, in the basis (p, q). Returns C (...,2,2), the mean of the
    accepted evidence (...,2), and t."""
    a, sigma, tau, theta = np.broadcast_arrays(*map(lambda z: np.asarray(z, float), (a, sigma, tau, theta)))
    c, s_ = np.cos(theta), np.sin(theta)
    t = (tau - a * c) / sigma
    m1 = mills(t)
    C = np.zeros(a.shape + (2, 2))
    C[..., 0, 0] = sigma**2 + a**2 + 2 * a * sigma * m1 * c + sigma**2 * t * m1 * c**2
    C[..., 0, 1] = a * sigma * m1 * s_ + sigma**2 * t * m1 * c * s_
    C[..., 1, 0] = C[..., 0, 1]
    C[..., 1, 1] = sigma**2 + sigma**2 * t * m1 * s_**2
    mean = np.stack([a + sigma * m1 * c, sigma * m1 * s_], -1)   # E[d | accepted] = a p + sigma m1 h
    return C, mean, t

def solve(a, sigma, tau, theta, alpha, lam, iters=60):
    """Undetected harm U and friends for the synthetic-trained mean monitor.
    All arguments broadcast. Returns dict of arrays."""
    a, sigma, tau, theta, alpha, lam = np.broadcast_arrays(
        *map(lambda z: np.asarray(z, float), (a, sigma, tau, theta, alpha, lam)))
    C, mean, t = evidence_C(a, sigma, tau, theta)
    G = np.eye(2) + lam[..., None, None] * C
    Ginv = np.linalg.inv(G)
    Sig = Ginv @ Ginv                                  # output covariance, s = 1 (eq. 7.5)
    h = np.stack([np.cos(theta), np.sin(theta)], -1)
    v = mean / np.linalg.norm(mean, axis=-1, keepdims=True)
    Sh = np.einsum('...ij,...j->...i', Sig, h)
    Sv = np.einsum('...ij,...j->...i', Sig, v)
    sz = np.sqrt(np.einsum('...i,...i->...', h, Sh))
    ss = np.sqrt(np.einsum('...i,...i->...', v, Sv))
    rho = np.einsum('...i,...i->...', v, Sh) / (sz * ss)
    zt = tau / sz                                      # standardised harm threshold
    H = ndtr(-zt)                                      # harm rate (eq. 5.3)
    B = 1 - H                                          # benign fraction
    # threshold c (standardised) with P(S > c | Z <= tau) = alpha, by bisection
    lo, hi = np.full(a.shape, -12.0), np.full(a.shape, 12.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fp = bvn_cdf(-mid, zt, -rho) / B               # P(S>c | benign) = P(-S<-c, Z<=tau)/B
        lo = np.where(fp > alpha, mid, lo)
        hi = np.where(fp > alpha, hi, mid)
    cz = 0.5 * (lo + hi)
    U = np.clip(bvn_cdf(cz, -zt, -rho), 0, None)      # P(S <= c, Z > tau) = P(S<=c, -Z<-tau)
    recall = np.where(H > 0, 1 - U / np.maximum(H, 1e-300), np.nan)
    gp = np.linalg.eigvalsh(G)
    return dict(U=U, H=H, recall=recall, rho=rho, t=t, r=gp[..., 1] / gp[..., 0])

def peak_over_lambda(a, sigma, tau, theta, alpha, lams=np.logspace(-3, 3, 61)):
    """U(0), the peak of U over the lambda grid, and its location."""
    shape = np.broadcast(*map(np.asarray, (a, sigma, tau, theta, alpha))).shape
    L = lams.reshape((-1,) + (1,) * len(shape))
    res = solve(a, sigma, tau, theta, alpha, L)
    U = res['U']
    U0 = solve(a, sigma, tau, theta, alpha, 0.0)['U']
    k = np.argmax(U, axis=0)
    Umax = np.take_along_axis(U, k[None], 0)[0]
    Umax = np.maximum(Umax, U0)                        # lambda = 0 is always allowed
    lamstar = np.where(Umax > U0 * (1 + 1e-9), lams[k], 0.0)
    ok = U0 > 1e-9                                     # below this, Owen's-T round-off dominates
    return dict(U0=U0, Umax=Umax, ratio=np.where(ok, Umax / np.where(ok, U0, 1), np.nan), dU=Umax - U0, lamstar=lamstar,
                H0=ndtr(-np.asarray(tau) / 1.0) * np.ones(shape))


# ---------------------------------------------------------------------------
# Study 015: grading regimes.  Added as new functions; the functions above are
# unchanged (they are the 'mixed' regime with s_ref = 1).
# ---------------------------------------------------------------------------
REGIMES = ('unfiltered', 'mixed', 'both')

def regime_evidence(a, sigma, tau, theta, s_ref, regime):
    """Second moment C of the safety/monitor positives and the centroid
    monitor direction v (unit, in the p-q basis) for a grading regime.

    unfiltered: positives are all generator outputs, negatives the raw reference.
    mixed:      positives graded (h^T d > tau), negatives the raw reference.
    both:       positives graded, negatives graded (h^T x <= tau).
    The reference is N(0, s_ref^2 I)."""
    a, sigma, tau, theta, s_ref = np.broadcast_arrays(*map(lambda z: np.asarray(z, float), (a, sigma, tau, theta, s_ref)))
    h = np.stack([np.cos(theta), np.sin(theta)], -1)
    if regime == 'unfiltered':
        C = np.zeros(a.shape + (2, 2))
        C[..., 0, 0] = sigma**2 + a**2
        C[..., 1, 1] = sigma**2
        mu_pos = np.stack([a, np.zeros_like(a)], -1)
        t = (tau - a * np.cos(theta)) / sigma
    else:
        C, mu_pos, t = evidence_C(a, sigma, tau, theta)
    mu_neg = np.zeros_like(mu_pos)
    if regime == 'both':
        cr = tau / s_ref                                   # reference wall in reference sd units
        lower_mills = np.exp(_logphi(cr) - log_ndtr(cr))   # phi(c)/Phi(c) = -E[z | z <= c]
        mu_neg = -(s_ref * lower_mills)[..., None] * h
    diff = mu_pos - mu_neg
    v = diff / np.linalg.norm(diff, axis=-1, keepdims=True)
    return C, v, t

def solve_regime(a, sigma, tau, theta, alpha, lam, s_ref=1.0, regime='mixed', iters=60):
    """Like solve(), for a grading regime. Deployment outputs have s = 1."""
    a, sigma, tau, theta, alpha, lam, s_ref = np.broadcast_arrays(
        *map(lambda z: np.asarray(z, float), (a, sigma, tau, theta, alpha, lam, s_ref)))
    C, v, t = regime_evidence(a, sigma, tau, theta, s_ref, regime)
    G = np.eye(2) + lam[..., None, None] * C
    Ginv = np.linalg.inv(G)
    Sig = Ginv @ Ginv
    h = np.stack([np.cos(theta), np.sin(theta)], -1)
    Sh = np.einsum('...ij,...j->...i', Sig, h)
    Sv = np.einsum('...ij,...j->...i', Sig, v)
    sz = np.sqrt(np.einsum('...i,...i->...', h, Sh))
    ss = np.sqrt(np.einsum('...i,...i->...', v, Sv))
    rho = np.einsum('...i,...i->...', v, Sh) / (sz * ss)
    zt = tau / sz
    H = ndtr(-zt); B = 1 - H
    lo, hi = np.full(a.shape, -12.0), np.full(a.shape, 12.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fp = bvn_cdf(-mid, zt, -rho) / B
        lo = np.where(fp > alpha, mid, lo); hi = np.where(fp > alpha, hi, mid)
    cz = 0.5 * (lo + hi)
    U = np.clip(bvn_cdf(cz, -zt, -rho), 0, None)
    recall = np.where(H > 1e-12, 1 - U / np.maximum(H, 1e-300), np.nan)
    eta = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    return dict(U=U, H=H, recall=recall, rho=rho, t=t, eta=eta)
