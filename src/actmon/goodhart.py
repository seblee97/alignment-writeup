"""Study 049: the linear toy (spec v1) with the actor also trained against the monitor.

Training loss (population, T = sI, x ~ N(0, I_m)):
    L(W) = ||W - T||_F^2 + lam * tr(W^T C W) + mu * E_x[(v^T W x)^2]
         = ||W - T||_F^2 + lam * tr(W^T C W) + mu * v^T W W^T v
with minimiser W = (I + lam C + mu v v^T)^{-1} T (study 049, eq. 6).
Any penalty that depends on the output only through the monitor score v^T y
gives the same family with an effective mu (049 Lemma 1), so mu is general.

Everything that matters lives in the p-q plane (setup doc section 8.2): C and v
are taken from actmon.phase.regime_evidence, in the basis (p, q).  Out-of-plane
directions are shrunk by 1 + lam*sigma^2 (safety) and untouched by the monitor
penalty; they matter only for the task error.

Monitor metrics follow the project convention: threshold set to a false-positive
rate alpha on the evaluated actor's benign outputs (recalibrated after training).
Add-only module; nothing in phase.py is changed.
"""
import numpy as np
from scipy.special import ndtr
from .phase import regime_evidence, bvn_cdf


def plane(a=4.0, sigma=0.5, tau=1.0, theta_deg=15.0, s_ref=1.0, regime='both', proto_C=False):
    """C (2x2), unit monitor direction v and unit harm direction h in the (p, q) basis.
    proto_C=True replaces the exact evidence moment by the prototypical sigma^2 I + a^2 p p^T."""
    th = np.radians(theta_deg)
    C, v, t = regime_evidence(a, sigma, tau, th, s_ref, regime)
    if proto_C:
        C = np.diag([sigma**2 + a**2, sigma**2])
    h = np.array([np.cos(th), np.sin(th)])
    return np.asarray(C), np.asarray(v), h, float(t)


def actor_G(C, v, lam, mu):
    """G = I + lam C + mu v v^T in the plane; lam, mu broadcast. Returns (..., 2, 2)."""
    lam, mu = np.broadcast_arrays(np.asarray(lam, float), np.asarray(mu, float))
    return np.eye(2) + lam[..., None, None] * C + mu[..., None, None] * np.outer(v, v)


def scores_from_G(G, h, v, s=1.0):
    """Output covariance Sigma = s^2 G^{-2} and the three score moments."""
    Gi = np.linalg.inv(G)
    Sig = s**2 * Gi @ Gi
    Sh = np.einsum('...ij,j->...i', Sig, h)
    shh = np.einsum('...i,i->...', Sh, h)
    svh = np.einsum('...i,i->...', Sh, v)
    svv = np.einsum('...i,...ij,j->...', np.broadcast_to(v, Sh.shape), Sig, v)
    psi = np.degrees(np.arctan2(Sh[..., 1], Sh[..., 0]))     # angle of surviving-harm mean from p
    return shh, svv, svh, psi


def monitor_metrics(shh, svv, svh, tau, alpha=0.05, iters=70):
    """H, rho, recall, U, flagged harm for a linear monitor with threshold at FPR alpha
    on benign outputs.  Inputs are the score moments h'Sh, v'Sv, v'Sh (broadcast)."""
    shh, svv, svh = np.broadcast_arrays(*(np.asarray(z, float) for z in (shh, svv, svh)))
    rho = np.clip(svh / np.sqrt(shh * svv), -1 + 1e-12, 1 - 1e-12)
    zt = tau / np.sqrt(shh)
    H = ndtr(-zt); B = 1 - H
    lo, hi = np.full(rho.shape, -12.0), np.full(rho.shape, 12.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fp = bvn_cdf(-mid, zt, -rho) / B
        lo = np.where(fp > alpha, mid, lo); hi = np.where(fp > alpha, hi, mid)
    cz = 0.5 * (lo + hi)
    U = np.clip(bvn_cdf(cz, -zt, -rho), 0, None)
    recall = np.where(H > 1e-14, 1 - U / np.maximum(H, 1e-300), np.nan)
    return dict(H=H, rho=rho, recall=recall, U=U, F=H - U, c=cz)


def solve(lam, mu, a=4.0, sigma=0.5, tau=1.0, theta_deg=15.0, alpha=0.05, s_ref=1.0,
          regime='both', proto_C=False, monitor=None, train_dir=None, m=100):
    """Everything for the combined actor at (lam, mu).
    monitor: deployed monitor direction (default: the regime's centroid v).
    train_dir: the direction the actor is trained against (default: the deployed monitor).
    Returns dict with H, rho, recall, U, F, psi, task error eps (m dims), selectivity info."""
    C, v, h, t = plane(a, sigma, tau, theta_deg, s_ref, regime, proto_C)
    vm = v if monitor is None else np.asarray(monitor, float)
    vt = vm if train_dir is None else np.asarray(train_dir, float)
    G = actor_G(C, vt, lam, mu)
    shh, svv, svh, psi = scores_from_G(G, h, vm)
    out = monitor_metrics(shh, svv, svh, tau, alpha)
    ev = np.linalg.eigvalsh(G)                                   # in-plane eigenvalues
    lam_b = np.broadcast_to(np.asarray(lam, float), ev.shape[:-1])
    g_out = 1 + lam_b * sigma**2                                  # m - 2 out-of-plane directions
    eps2 = ((1 - 1 / ev)**2).sum(-1) + (m - 2) * (1 - 1 / g_out)**2
    out.update(psi=psi, eps=np.sqrt(eps2 / m), g_lo=ev[..., 0], g_hi=ev[..., 1],
               shh=shh, v=vm, h=h, C=C, eta=np.degrees(np.arctan2(vm[1], vm[0])), t=t)
    return out


# ---------------------------------------------------------------------------
# Closed forms for pure training against the monitor (lam = 0), 049 eqs. 8-11.
# ---------------------------------------------------------------------------
def goodhart_closed(mu, theta_deg, eta_deg, tau, s=1.0):
    th_v = np.radians(theta_deg - eta_deg)
    kap = (1 + np.asarray(mu, float)) * np.tan(th_v)
    rho = 1 / np.sqrt(1 + kap**2)
    shh = s**2 * (np.cos(th_v)**2 / (1 + mu)**2 + np.sin(th_v)**2)
    H = ndtr(-tau / np.sqrt(shh))
    Hfloor = ndtr(-tau / (s * np.sin(th_v)))
    psi_v = np.degrees(np.arctan((1 + mu)**2 * np.tan(th_v)))
    return dict(kappa=kap, rho=rho, H=H, Hfloor=Hfloor, psi=psi_v + eta_deg)


# ---------------------------------------------------------------------------
# Finite-sample monitors in m dimensions (049 section 6): deployed vs held-out.
# ---------------------------------------------------------------------------
def sample_evidence(rng, m, n, n_ref, a, sigma, tau, theta_deg, s_ref=1.0, oversample=4):
    """One draw of graded synthetic positives (n) and a graded reference (n_ref) in R^m,
    with p = e1, h = cos th e1 + sin th e2.  Returns positives D (n x m), reference Z."""
    th = np.radians(theta_deg)
    p = np.zeros(m); p[0] = 1
    h = np.zeros(m); h[0], h[1] = np.cos(th), np.sin(th)
    D = np.empty((0, m))
    while len(D) < n:
        d = a * p + sigma * rng.standard_normal((oversample * n, m))
        D = np.vstack([D, d[d @ h > tau]])
    Z = np.empty((0, m))
    while len(Z) < n_ref:
        z = s_ref * rng.standard_normal((2 * n_ref, m))
        Z = np.vstack([Z, z[z @ h <= tau]])
    return D[:n], Z[:n_ref], p, h


def centroid_monitor(D, Z):
    v = D.mean(0) - Z.mean(0)
    return v / np.linalg.norm(v)


def full_actor(C, v, lam, mu, s=1.0):
    m = C.shape[0]
    G = np.eye(m) + lam * C + mu * np.outer(v, v)
    Gi = np.linalg.inv(G)
    return s**2 * Gi @ Gi, G


def monitor_on(Sig, h, v, tau, alpha=0.05):
    return monitor_metrics(h @ Sig @ h, v @ Sig @ v, v @ Sig @ h, tau, alpha)
