"""Exact linear-model quantities behind the lambda-sweep animations.

Report conventions (manual_latex_writeup/report.tex, linear_model_one_example_right.py):
tau = 1, a = 4, sigma = 0.5, theta = 15 deg, h at 40 deg, alpha = 5%, population monitor v = p.
The base harm rate H0 sets the task scale s = tau / Phi^-1(1 - H0); call set_base_rate(H0) to change it.
"""
import numpy as np
from scipy.stats import norm, multivariate_normal

tau = 1.0
a, sigma = 4.0, 0.5
theta = np.radians(15)
phi = np.radians(40)
alpha = 0.05


def unit(t):
    return np.array([np.cos(t), np.sin(t)])


h = unit(phi)                                   # true harm direction
p = unit(phi - theta)                           # generator (explicit) direction
q = (h - np.cos(theta) * p) / np.sin(theta)     # implicit direction, perpendicular to p
v = p.copy()                                    # population monitor direction

# second moment of the accepted synthetic examples (report, "Training")
t = (tau - a * np.cos(theta)) / sigma
m1 = norm.pdf(t) / norm.sf(t)
I = np.eye(2)
C = sigma**2 * I + a**2 * np.outer(p, p) + a * sigma * m1 * (np.outer(p, h) + np.outer(h, p)) + sigma**2 * t * m1 * np.outer(h, h)

H0 = 0.40
s = tau / norm.isf(H0)


def set_base_rate(base_rate):
    """Set the base harm rate H0 and the task scale s it implies."""
    global H0, s
    H0 = base_rate
    s = tau / norm.isf(H0)
    return s


def Ginv(lam):
    return np.linalg.inv(I + lam * C)


def stats(lam):
    """Exact rates at safety strength lam, with the threshold c set to a false-positive rate alpha on benign outputs."""
    Gi = Ginv(lam)
    S = s**2 * Gi @ Gi
    sv = np.sqrt(v @ S @ v)
    sh = np.sqrt(h @ S @ h)
    rho = v @ S @ h / (sv * sh)
    u = tau / sh
    H = norm.sf(u)

    def fp(c):                                  # P(S_std > c, Z_std <= u)
        return norm.cdf(u) - multivariate_normal.cdf([c, u], mean=[0, 0], cov=[[1, rho], [rho, 1]])

    lo, hi = -12, 12
    for _ in range(60):
        c = (lo + hi) / 2
        if fp(c) > alpha * (1 - H):
            lo = c
        else:
            hi = c
    c = (lo + hi) / 2
    TP = norm.sf(c) - fp(c)
    return dict(Gi=Gi, rho=rho, H=H, c=c * sv, cstd=c, TP=TP, U=H - TP, sv=sv, sh=sh, u=u)
