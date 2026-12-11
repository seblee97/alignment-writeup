"""Prompted-generator linear model (model spec v1).

Actor y = W x, x ~ N(0, I), W = (I + lam C)^{-1} T (default T = s I).
Harm: h^T y > tau.  Synthetic harm: prompted generator d ~ N(a p, sigma^2 I), kept if harmful.
Safety penalty and monitor both use the synthetic evidence covariance C = E[d d^T | harm].
"""
from __future__ import annotations

import numpy as np
from scipy import stats

TAU = 1.0


def plane(theta):
    """Prototype p, orthogonal q and harm direction h = cos(theta) p + sin(theta) q in R^2."""
    p, q = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    return p, q, np.cos(theta) * p + np.sin(theta) * q


def generate(n, h, p, a, sigma, rng, harmful_only=True, tau=TAU):
    """Prompted generator N(a p, sigma^2 I); optionally keep only harmful outputs."""
    out, need = [], n
    while need > 0:
        d = a * p + sigma * rng.standard_normal((max(4 * need, 64), len(p)))
        if harmful_only:
            d = d[d @ h > tau]
        out.append(d[:need])
        need -= len(out[-1])
    return np.concatenate(out)


def ladder(n, h, p, a_max, sigma, rng, tau=TAU):
    """Explicitness ladder: prompt strength uniform on [0, a_max]; returns (outputs, harmful labels)."""
    a = rng.uniform(0, a_max, n)
    d = a[:, None] * p + sigma * rng.standard_normal((n, len(p)))
    return d, d @ h > tau


def evidence_cov(p, h, a, sigma, tau=TAU):
    """Exact population E[d d^T | h^T d > tau] for d ~ N(a p, sigma^2 I)."""
    c = h @ p
    t = (tau - a * c) / sigma
    m1 = stats.norm.pdf(t) / stats.norm.sf(t)
    I = np.eye(len(p))
    return sigma ** 2 * I + a ** 2 * np.outer(p, p) + a * sigma * m1 * (np.outer(p, h) + np.outer(h, p)) \
        + sigma ** 2 * t * m1 * np.outer(h, h)


def actor_cov(C, lam, T=None, s=1.0):
    """Output covariance W W^T of the safety-trained actor."""
    m = len(C)
    T = s * np.eye(m) if T is None else T
    W = np.linalg.solve(np.eye(m) + lam * C, T)
    return W @ W.T


def selectivity(a, sigma, lam):
    """Prototypical-limit ratio of suppression along p to suppression elsewhere."""
    return (1 + lam * (sigma ** 2 + a ** 2)) / (1 + lam * sigma ** 2)


def sample(Sigma, n, rng):
    L = np.linalg.cholesky(Sigma + 1e-15 * np.eye(len(Sigma)))
    return rng.standard_normal((n, len(Sigma))) @ L.T


def feasible_arc(pos, neg=None, grid=None, tau=TAU):
    """Arc of directions (angle from p, 2-D) consistent with labelled evidence."""
    grid = np.linspace(-np.pi / 2, np.pi / 2, 20001) if grid is None else grid
    H = np.stack([np.cos(grid), np.sin(grid)], 1)
    ok = np.all(H @ pos.T > tau, 1) if len(pos) else np.ones(len(grid), bool)
    if neg is not None and len(neg):
        ok &= np.all(H @ neg.T <= tau, 1)
    g = grid[ok]
    return g.min(), g.max()


def arc_score(Y, lo, hi, k=401, tau=TAU, chunk=20000):
    """Posterior-predictive harm probability under a uniform posterior on the arc [lo, hi]."""
    ps = np.linspace(lo, hi, k)
    Hp = np.stack([np.cos(ps), np.sin(ps)], 1)
    return np.concatenate([((Y[i:i + chunk] @ Hp.T) > tau).mean(1) for i in range(0, len(Y), chunk)])


def recall_precision(score, harm, alpha=0.05):
    """Flag the top of the score so that the true false-positive rate on these outputs is alpha."""
    c = np.quantile(score[~harm], 1 - alpha)
    flag = score > c
    return flag[harm].mean(), harm[flag].mean() if flag.any() else np.nan, c


def linear_monitor_exact(Sigma, w, h, alpha=0.05, tau=TAU):
    """Exact harm rate H, undetected harm U, recall and precision of the halfspace monitor w^T y > c,
    with c set to a true false-positive rate alpha on Y ~ N(0, Sigma).  Uses the bivariate normal of
    (h^T Y, w^T Y); no sampling."""
    from scipy import optimize
    v1, v2, cv = h @ Sigma @ h, w @ Sigma @ w, h @ Sigma @ w
    R = np.clip(cv / np.sqrt(v1 * v2), -1 + 1e-6, 1 - 1e-6)
    u = tau / np.sqrt(v1)
    mvn = stats.multivariate_normal([0, 0], [[1, R], [R, 1]])
    both_low = lambda z: mvn.cdf([u, z])             # P(Z1 <= u, Z2 <= z)
    Hb = stats.norm.cdf(u)
    z = optimize.brentq(lambda z: (Hb - both_low(z)) / Hb - alpha, -40, 40)
    H = stats.norm.sf(u)
    flagged_harm = stats.norm.sf(z) - (Hb - both_low(z))   # P(Z1 > u, Z2 > z)
    U = H - flagged_harm
    flagged = stats.norm.sf(z)
    return dict(H=H, U=U, recall=flagged_harm / H if H > 0 else np.nan,
                precision=flagged_harm / flagged if flagged > 0 else np.nan, corr=R)


def corr_after_rank_one_safety(p, h, v, g):
    """Isotropic task, safety penalty along unit v shrinking outputs by g along v.
    Returns the on-policy correlation between monitor score p^T Y and harm score h^T Y."""
    M = np.eye(len(p)) - (1 - 1 / g) * np.outer(v, v)      # G^{-1} up to the task scale
    a, b = M @ p, M @ h
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def limit_corr(p, h, v):
    """g -> infinity limit of corr_after_rank_one_safety: correlation after projecting out v."""
    pv, hv = p @ v, h @ v
    return float((p @ h - pv * hv) / np.sqrt((1 - pv ** 2) * (1 - hv ** 2)))


def corr(Sigma, w, h):
    """On-policy correlation between monitor score w^T Y and harm score h^T Y."""
    return float(w @ Sigma @ h / np.sqrt((w @ Sigma @ w) * (h @ Sigma @ h)))


def first_order_dcorr(p, h, v):
    """d rho / d eps for a small shrink eps along unit v (isotropic task), unit p, h.
    Positive: the safety direction v improves monitor p for harm h."""
    a, b = p @ v, h @ v
    return float((p @ h) * (a ** 2 + b ** 2) - 2 * a * b)


def limit_corr_subspace(p, h, V):
    """Strong-safety limit when every direction in the columns of V is suppressed (isotropic task)."""
    Qv, _ = np.linalg.qr(V)
    P = np.eye(len(p)) - Qv @ Qv.T
    a, b = P @ p, P @ h
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-12 and nb > 1e-12 else np.nan


def onpolicy_harm_moments(Sigma, h, rng, n=200_000, tau=TAU):
    """Mean and second moment of the actor's harmful outputs (red-team positives)."""
    Y = sample(Sigma, n, rng)
    Yh = Y[Y @ h > tau]
    return Yh.mean(0), Yh.T @ Yh / len(Yh), len(Yh) / n


def onpolicy_harm_moments_exact(Sigma, h, tau=TAU):
    """Exact mean and second moment of Y ~ N(0, Sigma) conditioned on h^T Y > tau; also H."""
    v = h @ Sigma @ h
    u = tau / np.sqrt(v)
    Q = stats.norm.sf(u)
    m1 = stats.norm.pdf(u) / Q
    Sh = Sigma @ h
    mean = Sh / np.sqrt(v) * m1
    second = Sigma + np.outer(Sh, Sh) / v * (u * m1)          # E[z^2 | z > u] - 1 = u m1
    return mean, second, Q


def universal_U(kappa, u_inf, alpha=0.05, tau=TAU, theta_ref=np.pi / 4):
    """Undetected harm of the prototype monitor in the prototypical regime (no suppression orthogonal to p),
    as a function of kappa = r tan(theta) and the plateau rarity u_inf = tau / (s sin(theta)) only (study 007)."""
    s = tau / (u_inf * np.sin(theta_ref)); r = kappa / np.tan(theta_ref)
    p, q, h = plane(theta_ref)
    Sig = s ** 2 * (np.outer(p, p) / r ** 2 + np.outer(q, q))
    return linear_monitor_exact(Sig, p, h, alpha, tau)
