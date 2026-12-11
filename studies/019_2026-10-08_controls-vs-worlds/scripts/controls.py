"""Study 019: undetected harm U and task error eps as functions of the experimenter's controls, in several worlds.
World: theta (generator misalignment), H0 (base harm rate; tau = Phi^-1(1 - H0), s = 1), style strength s_sty
(generator style offset b = s_sty * sigma along u, orthogonal to p and h; study 017).
Controls: grading regime ('unfiltered', 'mixed', 'both'), generator prompting (a, sigma), alpha, negatives source
('generic' or 'matched'), and lambda (traded against eps). Reference: N(0, I) (H_ref = H0)."""
import numpy as np
from scipy.stats import norm
from scipy.special import log_ndtr
from phase import _logphi
from style import evidence3, solve_nd, basis
from budget import eps_task, lam_for_budget

GENS = {'cartoon': (4.0, 0.5), 'sharp': (2.0, 0.5), 'realistic': (1.25, 0.5), 'varied': (1.6, 0.8)}

def setup(theta, H0, s_sty, regime, gen, negatives):
    a, sigma = GENS[gen]
    tau = norm.isf(H0); b = s_sty * sigma
    C, mpos, t = evidence3(a, sigma, b, tau, theta, graded=(regime != 'unfiltered'))
    h = basis(theta)
    neg = np.zeros(3)
    if negatives == 'matched':
        neg = neg + np.array([0, 0, b])
    if regime == 'both':
        neg = neg - np.exp(_logphi(tau) - log_ndtr(tau)) * h          # graded reference, s_ref = 1
    rej = norm.cdf(t)
    return dict(C=C, v=mpos - neg, h=h, tau=tau, sigma=sigma, a=a, b=b, rej=rej)

def at_eps(S, eps, alpha, m=100):
    lam = lam_for_budget(S['C'], S['sigma'], np.asarray(eps, float), m)
    r = solve_nd(S['C'], S['v'], S['h'], S['tau'], alpha, lam)
    r['lam'] = lam
    return r
