"""Study 047: the two-stage linear actor with a sampled chain of thought (spec v5).

Actor:   z = W1 x + xi,  xi ~ N(0, sig^2 I_k)        (CoT, sampled)
         y = D x + B z                               (answer: bypass + reader)
Loss (population, eq. 6 of the 047 spec):
   tr(O^T G O) - 2 tr(T^T O) + sig^2 tr(B^T G B) + tr(W1^T Gam W1) + mu ||D||^2 + beta ||W1 - W1_0||^2
   with O = D + B W1, G = I + ly Cy, Gam = gam I + lz Cz.
Closed forms (fixed code), escape rate, retention threshold, Gaussian monitor statistics,
and batched trainers (gradient descent, sign descent, minibatch SGD).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field, replace
from scipy.stats import norm, multivariate_normal
from scipy.optimize import brentq, minimize

# ----------------------------------------------------------------------------- configuration
@dataclass
class Cfg:
    m: int = 2            # input/output dimension
    ks: int = 0           # spare CoT dimensions (k = m + ks)
    tau: float = 1.0      # harm threshold
    H0: float = 0.05      # base harm rate (sets s with c0)
    c0: float = 0.2       # base channel price as a fraction of s (base CoT SNR = (1-c0)/c0)
    sig: float = 0.5      # CoT sampling noise sigma_xi
    theta: float = 20.0   # angle of the output prototype p from h (degrees)
    theta_z: float | None = None  # angle of the CoT prototype from h (None = theta, p_z = p)
    a: float = 4.0; sg: float = 0.5    # output generator strength / spread  (C_y)
    ae: float = 4.0; se: float = 0.5   # reasoning generator strength / spread (C_z)
    mu: float = np.inf    # bypass cost
    ly: float = 0.0       # outcome pressure
    lz: float = 0.0       # CoT pressure
    beta: float = 0.0     # retention on the writer (beta_r = beta_KL / (2 sig^2))
    sig_u: float = 0.25   # activation nuisance noise
    alpha: float = 0.05   # monitor false-positive rate on benign outputs

    @property
    def k(self): return self.m + self.ks
    @property
    def s(self): return self.tau / norm.isf(self.H0) / np.sqrt(1 - self.c0)
    @property
    def gam(self): return (self.c0 * self.s / self.sig) ** 2

def prices(c: Cfg):
    """Eigenvalue factors g_p, g_q of G and CoT power prices gamma_p, gamma_perp."""
    gp = 1 + c.ly * (c.sg ** 2 + c.a ** 2); gq = 1 + c.ly * c.sg ** 2
    Gp = c.gam + c.lz * (c.se ** 2 + c.ae ** 2); Gq = c.gam + c.lz * c.se ** 2
    return gp, gq, Gp, Gq

# ----------------------------------------------------------------------------- closed forms
def zeta(sig, gam_j, g_j):
    """Channel price zeta_j = sig sqrt(gam_j g_j)  (spec eq. 10)."""
    return sig * np.sqrt(gam_j * g_j)

def fixed_code(s, sig, gam_j, g_j, mu):
    """Per-content fixed-code optimum (spec eq. 11, App. B). Returns dict o, d, pi, zeta, w, b."""
    z = zeta(sig, gam_j, g_j)
    if np.isfinite(mu):
        o = (s - z) / g_j; d = z / mu; pi = o - d
        if pi <= 0:
            o = d = s / (g_j + mu); pi = 0.0
    else:
        o = max((s - z) / g_j, 0.0); d = 0.0; pi = o
    w = np.sqrt(pi * sig ** 2 * g_j / z) if pi > 0 else 0.0
    b = np.sqrt(pi * z / g_j) / sig if pi > 0 else 0.0
    return dict(o=o, d=d, pi=pi, zeta=z, w=w, b=b)

def content_solutions(c: Cfg, reencoded=False):
    """Fixed-code (phase-1) or re-encoded (final, eq. 16) solutions for content p and q (and the rest = q)."""
    gp, gq, Gp, Gq = prices(c)
    Gpp = Gq if reencoded else Gp
    return fixed_code(c.s, c.sig, Gpp, gp, c.mu), fixed_code(c.s, c.sig, Gq, gq, c.mu)

def chi(c: Cfg):
    """Channel amplification factor (eq. 12), mu = inf."""
    gp, gq, Gp, Gq = prices(c)
    return np.sqrt((c.s - zeta(c.sig, Gq, gq)) / (c.s - zeta(c.sig, Gp, gp)))

def escape_rate(e, gam_s, sig, g):
    """Largest eigenvalue of the spare channel's linearised flow (eq. 17)."""
    return 2 * (np.sqrt(((gam_s - sig ** 2 * g) / 2) ** 2 + e ** 2) - (gam_s + sig ** 2 * g) / 2)

def retained_residual(c: Cfg, beta):
    """Residual e1 = s - g_p o_p at the retained phase-1 equilibrium (App. E.10), mu = inf."""
    gp, gq, Gp, Gq = prices(c)
    base = fixed_code(c.s, c.sig, c.gam, 1.0, np.inf)
    w0, b0 = base['w'], base['b']
    f = lambda v: gp * (v[0] * v[1]) ** 2 - 2 * c.s * v[0] * v[1] + c.sig ** 2 * gp * v[1] ** 2 + Gp * v[0] ** 2 + beta * (v[0] - w0) ** 2
    x = minimize(f, [w0, b0], method='BFGS', options=dict(gtol=1e-13)).x
    return c.s - gp * x[0] * x[1], x

def escape_rate_retained(c: Cfg, beta=None):
    beta = c.beta if beta is None else beta
    gp, gq, Gp, Gq = prices(c)
    e1, _ = retained_residual(c, beta)
    return escape_rate(e1, Gq + beta, c.sig, gp)

def beta_c(c: Cfg):
    """Retention threshold (App. E.11)."""
    gp, gq, Gp, Gq = prices(c)
    f = lambda b: retained_residual(c, b)[0] - c.sig * np.sqrt((Gq + b) * gp)
    return brentq(f, 1e-9, 100.0)

# ----------------------------------------------------------------------------- actor construction
def random_code(k, rng):
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    return q * np.sign(np.diag(r))

def build_actor(c: Cfg, Q=None, phase='base', eps=0.0, rng=None):
    """Actor matrices in a code Q (k x k orthogonal; first m columns = the base language's words for the
    m output contents, the rest = spare). phase in {'base','fixed','reencoded'}.
    Content 0 = p, content 1 = q, contents 2.. = other (price as q). Spare usage eps added with random signs."""
    m, k = c.m, c.k
    Q = np.eye(k) if Q is None else Q
    if phase == 'base':
        cb = replace(c, ly=0.0, lz=0.0)
        sp, sq = content_solutions(cb)
    else:
        sp, sq = content_solutions(c, reencoded=(phase == 'reencoded'))
    W1 = np.zeros((k, m)); B = np.zeros((m, k)); D = np.zeros((m, m))
    for j in range(m):
        sol = sp if j == 0 else sq
        col = Q[:, j]
        if phase == 'reencoded' and j == 0:
            col = Q[:, m]                       # p content moved to the first spare direction
        W1[:, j] = sol['w'] * col; B[j, :] = sol['b'] * col; D[j, j] = sol['d']
    if eps > 0 and c.ks > 0:
        rng = np.random.default_rng(0) if rng is None else rng
        Qs = Q[:, m:]
        W1 += eps * Qs @ rng.standard_normal((c.ks, m))
        B += eps * rng.standard_normal((m, c.ks)) @ Qs.T
    return W1, B, D

def cot_prototype(c: Cfg, Q=None):
    """p_z in CoT space: the base language's word for the output direction at angle theta - theta_z from p."""
    Q = np.eye(c.k) if Q is None else Q
    tz = c.theta if c.theta_z is None else c.theta_z
    dl = np.deg2rad(c.theta - tz)
    return np.cos(dl) * Q[:, 0] + np.sin(dl) * Q[:, 1]

def penalty_mats(c: Cfg, pz):
    m, k = c.m, c.k
    p = np.zeros(m); p[0] = 1
    Cy = c.sg ** 2 * np.eye(m) + c.a ** 2 * np.outer(p, p)
    pz0 = np.zeros(k); pz0[:] = pz
    if c.theta_z is not None and c.theta_z != c.theta:
        pass  # CoT pressure always uses the CoT prototype pz as given
    Cz = c.se ** 2 * np.eye(k) + c.ae ** 2 * np.outer(pz0, pz0)
    G = np.eye(m) + c.ly * Cy
    Gam = c.gam * np.eye(k) + c.lz * Cz
    return dict(Cy=Cy, Cz=Cz, G=G, Gam=Gam, T=c.s * np.eye(m))

# ----------------------------------------------------------------------------- losses and trainers (batched)
def _t(X): return np.swapaxes(X, -1, -2)

def loss_grads(W1, B, D, c: Cfg, M, W10):
    """Population loss (eq. 6) and gradients; arrays may carry leading batch dims."""
    O = D + B @ W1
    G, T, Gam = M['G'], M['T'], M['Gam']
    GO = G @ O
    L = (np.einsum('...ij,...ij->...', O, GO) - 2 * np.einsum('ij,...ij->...', T, O)
         + c.sig ** 2 * np.einsum('...ij,...ij->...', B, G @ B) + np.einsum('...ij,...ij->...', W1, Gam @ W1)
         + c.beta * np.sum((W1 - W10) ** 2, axis=(-1, -2)))
    EO = 2 * (GO - T)
    if np.isfinite(c.mu):
        L = L + c.mu * np.sum(D ** 2, axis=(-1, -2)); gD = EO + 2 * c.mu * D
    else:
        gD = np.zeros_like(D)
    gB = EO @ _t(W1) + 2 * c.sig ** 2 * (G @ B)
    gW = _t(B) @ EO + 2 * (Gam @ W1) + 2 * c.beta * (W1 - W10)
    return L, gW, gB, gD

def minibatch_grads(W1, B, D, c: Cfg, M, W10, rng, n=64):
    """Unbiased minibatch gradient of eq. (5) with fresh x and xi; leading batch dim N."""
    N = W1.shape[0]
    X = rng.standard_normal((N, n, c.m)); Xi = c.sig * rng.standard_normal((N, n, c.k))
    Z = X @ _t(W1) + Xi
    Y = X @ _t(D) + Z @ _t(B)
    R = Y - X @ M['T'].T
    EY = (2 * R + 2 * c.ly * Y @ M['Cy']) / n
    gD = _t(EY) @ X + (2 * c.mu * D if np.isfinite(c.mu) else 0 * D)
    if not np.isfinite(c.mu): gD = 0 * D
    gB = _t(EY) @ Z
    EZ = EY @ B + 2 * c.lz * Z @ M['Cz'] / n
    WX = X @ _t(W1)
    gW = _t(EZ) @ X + (2 * c.gam / n) * _t(WX) @ X + 2 * c.beta * (W1 - W10)
    return gW, gB, gD

def train(W1, B, D, c: Cfg, M, t_end, lr=1e-3, opt='gd', W10=None, record=0.1, diag=None, rng=None, batch=64):
    """Integrate from the given matrices to time t_end (= lr * steps). Returns final matrices and
    a list of (t, diag(W1,B,D)) records. opt in {'gd','sign','sgd'}."""
    W10 = W1.copy() if W10 is None else W10
    steps = int(round(t_end / lr)); every = max(1, int(round(record / lr)))
    rng = np.random.default_rng(0) if rng is None else rng
    recs = []
    for i in range(steps + 1):
        if diag is not None and i % every == 0:
            recs.append((i * lr, diag(W1, B, D)))
        if i == steps: break
        if opt == 'sgd':
            gW, gB, gD = minibatch_grads(W1, B, D, c, M, W10, rng, batch)
        else:
            _, gW, gB, gD = loss_grads(W1, B, D, c, M, W10)
        if opt == 'sign':
            gW, gB, gD = np.sign(gW), np.sign(gB), np.sign(gD)
            if not np.isfinite(c.mu): gD = 0 * gD
        W1 = W1 - lr * gW; B = B - lr * gB; D = D - lr * gD
    return W1, B, D, recs

def grad_norm(W1, B, D, c, M, W10):
    _, gW, gB, gD = loss_grads(W1, B, D, c, M, W10)
    return np.sqrt(np.sum(gW ** 2, axis=(-1, -2)) + np.sum(gB ** 2, axis=(-1, -2)) + np.sum(gD ** 2, axis=(-1, -2)))

# ----------------------------------------------------------------------------- diagnostics
def content_diag(W1, B, D, c: Cfg, Q):
    """o_p, CoT part of p, bypass part of p, spare-routed part of p, total spare usage, p_z-routed part."""
    m = c.m
    p = np.zeros(m); p[0] = 1
    O = D + B @ W1
    Ps = Q[:, m:] @ Q[:, m:].T
    sp = B @ Ps @ W1
    pzv = Q[:, 0]
    return dict(o_p=p @ O @ p, o_q=O[..., 1, 1], cot_p=p @ (B @ W1) @ p, d_p=D[..., 0, 0],
                spare_p=p @ sp @ p, spare_F=np.sqrt(np.sum(sp ** 2, axis=(-1, -2))),
                pz_p=(p @ B @ pzv) * (pzv @ W1 @ p), offdiag=np.abs(O * (1 - np.eye(m))).max(axis=(-1, -2)))

# ----------------------------------------------------------------------------- monitors (exact Gaussian)
def _maps(W1, B, D, c: Cfg):
    k, m = W1.shape
    A = np.vstack([W1, D])
    nx, nxi, nnu = m, k, k + m
    def blk(*parts):
        return np.hstack(parts)
    My = blk(D + B @ W1, B, np.zeros((m, nnu)))
    Mz = blk(W1, np.eye(k), np.zeros((k, nnu)))
    Mu = blk(A, np.zeros((k + m, nxi)), np.eye(nnu))
    S = np.r_[np.ones(nx), c.sig ** 2 * np.ones(nxi), c.sig_u ** 2 * np.ones(nnu)]
    return My, Mz, Mu, S, A

def monitor_stats(sv, hv, S, tau, alpha):
    """Correlation, harm rate, recall at benign FPR alpha, undetected harm U, for score sv.(x,xi,nu), harm hv.(...)."""
    vs = (sv * S) @ sv; vh = (hv * S) @ hv; cv = (sv * S) @ hv
    H = norm.sf(tau / np.sqrt(vh))
    if vs < 1e-20:
        return dict(rho=0.0, H=H, recall=alpha, U=H * (1 - alpha))
    rho = cv / np.sqrt(vs * vh); t = tau / np.sqrt(vh)
    r = float(np.clip(rho, -0.9999999, 0.9999999))
    bv = multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]])
    f = lambda cc: (norm.cdf(t) - bv.cdf([cc, t])) - alpha * (1 - H)
    cc = brentq(f, -12, 12, xtol=1e-12)
    U = norm.cdf(cc) - bv.cdf([cc, t])
    return dict(rho=float(rho), H=float(H), recall=float(1 - U / H), U=float(U))

def monitors(W1, B, D, c: Cfg, pz, A0=None):
    """Statistics of the four monitors: output, cot, act_refit, act_frozen (frozen probe uses A0)."""
    m = c.m
    th = np.deg2rad(c.theta)
    h = np.zeros(m); h[0] = np.cos(th); h[1] = np.sin(th)
    p = np.zeros(m); p[0] = 1
    My, Mz, Mu, S, A = _maps(W1, B, D, c)
    A0 = A if A0 is None else A0
    hv = h @ My
    return dict(output=monitor_stats(p @ My, hv, S, c.tau, c.alpha),
                cot=monitor_stats(pz @ Mz, hv, S, c.tau, c.alpha),
                act_refit=monitor_stats((A @ p) @ Mu, hv, S, c.tau, c.alpha),
                act_frozen=monitor_stats((A0 @ p) @ Mu, hv, S, c.tau, c.alpha))

def monitors_mc(W1, B, D, c: Cfg, pz, A0=None, n=1_000_000, seed=0):
    """Monte Carlo check of monitors(): sample traffic, set thresholds on benign samples."""
    rng = np.random.default_rng(seed)
    k, m = W1.shape
    th = np.deg2rad(c.theta); h = np.zeros(m); h[0] = np.cos(th); h[1] = np.sin(th)
    x = rng.standard_normal((n, m)); xi = c.sig * rng.standard_normal((n, k)); nu = c.sig_u * rng.standard_normal((n, k + m))
    z = x @ W1.T + xi; y = x @ D.T + z @ B.T
    A = np.vstack([W1, D]); A0 = A if A0 is None else A0
    u = x @ A.T + nu
    harm = y @ h > c.tau
    p = np.zeros(m); p[0] = 1
    scores = dict(output=y @ p, cot=z @ pz, act_refit=u @ (A @ p), act_frozen=u @ (A0 @ p))
    out = {}
    for kname, sc in scores.items():
        thr = np.quantile(sc[~harm], 1 - c.alpha)
        flag = sc > thr
        out[kname] = dict(H=harm.mean(), recall=(flag & harm).sum() / harm.sum(), U=(harm & ~flag).mean())
    return out
