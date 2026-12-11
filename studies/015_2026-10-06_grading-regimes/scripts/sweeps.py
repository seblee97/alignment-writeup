"""Study 015 sweeps. Baseline: a = 4, sigma = 0.5, theta = 15 deg, alpha = 5%,
H0 = 30%, H_ref = 30%; deployment scale s = 1."""
import sys, time; sys.path.insert(0, 'scripts')
import numpy as np
from scipy.stats import norm
from phase import solve_regime

tau_of = lambda H0: norm.isf(H0)                      # H0 = 1 - Phi(tau), s = 1
sref_of = lambda tau, Href: tau / norm.isf(Href)      # H_ref = 1 - Phi(tau / s_ref)
LAMS = np.logspace(-3, 3, 61)
B = dict(a=4.0, sigma=0.5, theta=np.radians(15), alpha=0.05, H0=0.30, Href=0.30)

def worst_rise(a, sigma, tau, theta, alpha, s_ref, regime):
    shape = np.broadcast(*map(np.asarray, (a, sigma, tau, theta, alpha, s_ref))).shape
    L = LAMS.reshape((-1,) + (1,) * len(shape))
    U = solve_regime(a, sigma, tau, theta, alpha, L, s_ref, regime)['U']
    U0 = solve_regime(a, sigma, tau, theta, alpha, 0.0, s_ref, regime)['U']
    Umax = np.maximum(U.max(0), U0)
    return Umax - U0, np.where(U0 > 1e-9, Umax / np.where(U0 > 1e-9, U0, 1), np.nan), U0

def at_matched_harm(a, sigma, tau, theta, alpha, s_ref, regime, frac=0.1):
    """Find lambda_90 with H(lambda) = frac * H0 by bisection in log lambda; return recall and rho there."""
    a, sigma, tau, theta, alpha, s_ref = np.broadcast_arrays(*map(lambda z: np.asarray(z, float), (a, sigma, tau, theta, alpha, s_ref)))
    H0 = solve_regime(a, sigma, tau, theta, alpha, 0.0, s_ref, regime)['H']
    lo, hi = np.full(a.shape, -4.0), np.full(a.shape, 4.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        H = solve_regime(a, sigma, tau, theta, alpha, 10**mid, s_ref, regime, iters=1)['H']
        lo = np.where(H > frac * H0, mid, lo); hi = np.where(H > frac * H0, hi, mid)
    lam = 10**(0.5 * (lo + hi))
    r = solve_regime(a, sigma, tau, theta, alpha, lam, s_ref, regime)
    return r['recall'], r['rho'], lam

t0 = time.time(); out = {}
tau0 = tau_of(B['H0']); sref0 = sref_of(tau0, B['Href'])

# F1: curves along lambda, baseline (prototypical) and near-wall generator
lam = np.logspace(-3, 2, 300); out['F1_lam'] = lam
for tag, (a, s, th) in {'proto': (4.0, 0.5, np.radians(15)), 'wall': (1.5, 1.0, np.radians(30))}.items():
    for reg in ['unfiltered', 'mixed', 'both']:
        r = solve_regime(a, s, tau0, th, B['alpha'], lam, sref0, reg)
        for k in ['U', 'H', 'recall', 'rho']:
            out[f'F1_{tag}_{reg}_{k}'] = r[k]
        out[f'F1_{tag}_{reg}_eta'] = float(np.atleast_1d(r['eta'])[0])
        out[f'F1_{tag}_t'] = float(np.atleast_1d(r['t'])[0])

# F2: generator plane, unfiltered vs mixed: recall at matched harm and worst-case rise
A = np.linspace(0.5, 6, 46); S = np.linspace(0.1, 2.0, 48)
AA, SS = np.meshgrid(A, S, indexing='ij')
for reg in ['unfiltered', 'mixed']:
    rec, rho, l90 = at_matched_harm(AA, SS, tau0, B['theta'], B['alpha'], sref0, reg)
    dU, R, U0 = worst_rise(AA, SS, tau0, B['theta'], B['alpha'], sref0, reg)
    out[f'F2_{reg}_recall'] = rec; out[f'F2_{reg}_dU'] = dU
out['F2_a'] = A; out['F2_sigma'] = S; out['F2_t'] = (tau0 - AA * np.cos(B['theta'])) / SS

# F3: both-graded, reference harm rate x misalignment: recall at matched harm, vs mixed
Hr = np.linspace(0.005, 0.48, 50); TH = np.radians(np.linspace(2, 45, 44))
HH, TT = np.meshgrid(Hr, TH, indexing='ij')
rb, rhob, _ = at_matched_harm(B['a'], B['sigma'], tau0, TT, B['alpha'], sref_of(tau0, HH), 'both')
rm, rhom, _ = at_matched_harm(B['a'], B['sigma'], tau0, TT, B['alpha'], sref_of(tau0, HH), 'mixed')
eta = solve_regime(B['a'], B['sigma'], tau0, TT, B['alpha'], 0.0, sref_of(tau0, HH), 'both')['eta']
out.update(F3_Href=Hr, F3_theta=np.degrees(TH), F3_recall_both=rb, F3_recall_mixed=rm, F3_eta=eta)

# F4: both-graded, reference harm rate x deployment base rate: worst-case rise vs mixed
H0s = np.linspace(0.01, 0.48, 48)
HR, H0g = np.meshgrid(Hr, H0s, indexing='ij')
tg = tau_of(H0g)
dUb, Rb, _ = worst_rise(B['a'], B['sigma'], tg, B['theta'], B['alpha'], sref_of(tg, HR), 'both')
dUm, Rm, _ = worst_rise(B['a'], B['sigma'], tg, B['theta'], B['alpha'], sref_of(tg, HR), 'mixed')
out.update(F4_Href=Hr, F4_H0=H0s, F4_dU_both=dUb, F4_dU_mixed=dUm, F4_R_both=Rb, F4_R_mixed=Rm)

np.savez('data/sweeps.npz', **out)
print('done %.1fs' % (time.time() - t0))
