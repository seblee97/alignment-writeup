"""Study 020: harm geometry. Harm rule for an output y (m dims) with in-plane part y2 (basis p, q) and off-plane norm R:
    harmful  <=>  h.y > tau0 + kappa * ||y||,  ||y|| = sqrt(|y2|^2 + R^2).
half-space: (tau0, kappa) = (tau, 0); cone: (0, c); mixed: (tau/2, kappa). Each is calibrated so that H0 = P(harm) for
y ~ N(0, I_m). The grader (on synthetic positives and, in the 'both' regime, on the N(0, I) reference) uses the same rule.
Everything reduces exactly to (y2, R): h lies in the plane, the off-plane part is isotropic, so the rule, C (plane block
plus one off-plane eigenvalue c_perp) and the monitor direction (in-plane) need only y2 and R. Moments and U by Monte Carlo
in these reduced coordinates."""
import numpy as np
from scipy.stats import norm, chi2
from scipy.optimize import brentq
from scipy.integrate import quad

M = 100
GENS = {'cartoon': (4.0, 0.5), 'sharp': (2.0, 0.5), 'realistic': (1.25, 0.5), 'varied': (1.6, 0.8)}

def H0_of(tau0, kappa, m=M):
    """P(s > tau0 + kappa sqrt(s^2 + V)), s ~ N(0,1), V ~ chi2_{m-1}."""
    if kappa == 0: return norm.sf(tau0)
    f = lambda s: norm.pdf(s) * chi2.cdf(max(((s - tau0) / kappa)**2 - s * s, 0.0), m - 1) if s > tau0 else 0.0
    return quad(f, max(tau0, 0), 12, limit=200)[0]

def rule(defn, H0, m=M):
    tau = norm.isf(H0)
    if defn == 'half': return tau, 0.0
    t0 = 0.0 if defn == 'cone' else tau / 2
    k = brentq(lambda k: H0_of(t0, k, m) - H0, 1e-6, 0.99)
    return t0, k

def harm(y2, R, h, t0, k):
    return y2 @ h > t0 + k * np.sqrt((y2**2).sum(-1) + R**2)

class Sampler:
    def __init__(self, n=1_000_000, m=M, seed=0):
        g = np.random.default_rng(seed)
        self.x2 = g.standard_normal((n, 2)); self.chi = np.sqrt(g.chisquare(m - 2, n)); self.m = m
        self.e2 = g.standard_normal((n, 2)); self.echi = np.sqrt(g.chisquare(m - 2, n))     # generator noise
        self.z2 = g.standard_normal((n, 2)); self.zchi = np.sqrt(g.chisquare(m - 2, n))     # reference

def evidence(S, theta, H0, defn, gen, regime='both'):
    a, sig = GENS[gen]; h = np.array([np.cos(theta), np.sin(theta)]); t0, k = rule(defn, H0, S.m)
    d2 = np.array([a, 0.0]) + sig * S.e2; Rd = sig * S.echi
    keep = harm(d2, Rd, h, t0, k) if regime != 'unfiltered' else np.ones(len(d2), bool)
    d2, Rd = d2[keep], Rd[keep]
    Cp = d2.T @ d2 / len(d2); cperp = (Rd**2).mean() / (S.m - 2); mpos = d2.mean(0)
    if regime == 'both':
        okz = ~harm(S.z2, S.zchi, h, t0, k); mneg = S.z2[okz].mean(0)
    else: mneg = np.zeros(2)
    return dict(Cp=Cp, cperp=cperp, v=mpos - mneg, h=h, t0=t0, k=k, rej=1 - keep.mean(), a=a, sigma=sig)

def eps_task(E, lam, m=M):
    ev = np.linalg.eigvalsh(E['Cp'])
    f = lambda c: (lam * c / (1 + lam * c))**2
    return (f(ev[0]) + f(ev[1]) + (m - 2) * f(E['cperp'])) / m

def lam_for_eps(E, eps, m=M):
    if eps <= 0: return 0.0
    lo, hi = -6.0, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if eps_task(E, 10**mid, m) < eps: lo = mid
        else: hi = mid
    return 10**((lo + hi) / 2)

def outcome(S, E, lam, alpha=0.05):
    Gi = np.linalg.inv(np.eye(2) + lam * E['Cp']); y2 = S.x2 @ Gi; R = S.chi / (1 + lam * E['cperp'])
    hm = harm(y2, R, E['h'], E['t0'], E['k']); sc = y2 @ E['v']
    thr = np.quantile(sc[~hm], 1 - alpha); U = np.mean(hm & (sc <= thr)); H = hm.mean()
    return dict(U=U, H=H, recall=1 - U / H if H > 0 else np.nan)
