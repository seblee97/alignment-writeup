"""Phase-diagram sweeps. Baseline: a = 4, sigma = 0.5, theta = 15 deg, alpha = 5%,
H0 = 30% (tau = Phi^-1(0.7)), s = 1. Saves data/sweeps.npz."""
import sys, time; sys.path.insert(0, 'scripts')
import numpy as np
from scipy.stats import norm
from phase import solve, peak_over_lambda

base = dict(a=4.0, sigma=0.5, theta=np.radians(15), alpha=0.05, H0=0.30)
tau_of = lambda H0: norm.isf(H0)            # H0 = 1 - Phi(tau / s), s = 1  (eq. 5.4)
out = {}
t0 = time.time()

# D1: base rate x misalignment
H0 = np.linspace(0.01, 0.48, 60); th = np.radians(np.linspace(1, 60, 60))
HH, TT = np.meshgrid(H0, th, indexing='ij')
r = peak_over_lambda(base['a'], base['sigma'], tau_of(HH), TT, base['alpha'])
out.update(D1_H0=H0, D1_theta=np.degrees(th), D1_ratio=r['ratio'], D1_dU=r['dU'], D1_lamstar=r['lamstar'], D1_U0=r['U0'])

# D2: generator push a x spread sigma
A = np.linspace(0.5, 6, 56); S = np.linspace(0.1, 2.0, 58)
AA, SS = np.meshgrid(A, S, indexing='ij')
r = peak_over_lambda(AA, SS, tau_of(base['H0']), base['theta'], base['alpha'])
tgrid = (tau_of(base['H0']) - AA * np.cos(base['theta'])) / SS
out.update(D2_a=A, D2_sigma=S, D2_ratio=r['ratio'], D2_dU=r['dU'], D2_t=tgrid, D2_lamstar=r['lamstar'])

# D3: FPR alpha x base rate
AL = np.linspace(0.005, 0.30, 60); H0b = np.linspace(0.01, 0.48, 60)
LL, HB = np.meshgrid(AL, H0b, indexing='ij')
r = peak_over_lambda(base['a'], base['sigma'], tau_of(HB), base['theta'], LL)
out.update(D3_alpha=AL, D3_H0=H0b, D3_ratio=r['ratio'], D3_dU=r['dU'], D3_U0=r['U0'])

# D4: lambda x theta at the baseline H0;  D5: lambda x H0 at the baseline theta
lam = np.logspace(-3, 2, 80)
LT, TH = np.meshgrid(lam, np.radians(np.linspace(1, 60, 60)), indexing='ij')
U = solve(base['a'], base['sigma'], tau_of(base['H0']), TH, base['alpha'], LT)['U']
U0 = solve(base['a'], base['sigma'], tau_of(base['H0']), TH, base['alpha'], 0.0)['U']
out.update(D4_lam=lam, D4_theta=np.linspace(1, 60, 60), D4_rel=U / U0)
LH, HH5 = np.meshgrid(lam, np.linspace(0.01, 0.48, 60), indexing='ij')
res = solve(base['a'], base['sigma'], tau_of(HH5), base['theta'], base['alpha'], LH)
U0 = solve(base['a'], base['sigma'], tau_of(HH5), base['theta'], base['alpha'], 0.0)['U']
out.update(D5_lam=lam, D5_H0=np.linspace(0.01, 0.48, 60), D5_rel=res['U'] / U0, D5_H=res['H'], D5_recall=res['recall'])
np.savez('data/sweeps.npz', **out)
print('done in %.1fs' % (time.time() - t0))
for k in ['D1_ratio', 'D2_ratio', 'D3_ratio']:
    print(k, float(np.nanmin(out[k])), float(np.nanmax(out[k])))
