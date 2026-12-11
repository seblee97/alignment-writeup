"""Study 018: task error and fixed-budget solves.
eps_task(lambda) = ||W - T||_F^2 / ||T||_F^2 for T = I_m and W = (I + lambda C)^-1, where C is known exactly in a
k-dimensional subspace (the p-q plane, or p-q-u with style) and equals sigma^2 I on the other m - k directions
(those directions are untouched by the grader's cut, setup doc eq. 6.8)."""
import numpy as np

def eps_task(C, sigma, lam, m):
    """C (...,k,k); sigma, lam broadcastable; returns relative task error."""
    lam = np.asarray(lam, float); sigma = np.asarray(sigma, float)
    ev = np.linalg.eigvalsh(C)                          # (...,k)
    k = C.shape[-1]
    inplane = ((lam[..., None] * ev / (1 + lam[..., None] * ev))**2).sum(-1)
    out = (m - k) * (lam * sigma**2 / (1 + lam * sigma**2))**2
    return (inplane + out) / m

def lam_for_budget(C, sigma, eps, m, lo=-6.0, hi=6.0, iters=60):
    """Bisection in log10(lambda) for eps_task = eps (monotone increasing in lambda)."""
    shape = np.broadcast_shapes(C.shape[:-2], np.shape(sigma), np.shape(eps))
    lo = np.full(shape, lo); hi = np.full(shape, hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        e = eps_task(C, sigma, 10**mid, m)
        lo = np.where(e < eps, mid, lo); hi = np.where(e < eps, hi, mid)
    return 10**(0.5 * (lo + hi))
