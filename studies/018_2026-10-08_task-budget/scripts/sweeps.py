"""Study 018 sweeps: everything at fixed task error. Default m = 100, H0 = 30%, theta = 15 deg, alpha = 5%."""
import sys, time; sys.path.insert(0, 'scripts')
import numpy as np
from scipy.stats import norm
import gen, style
from style import solve_nd
from budget import eps_task, lam_for_budget

t0 = time.time(); out = {}
TH = np.radians(15); AL = 0.05; H0 = 0.30; M = 100
GENS = {'cartoon': (float(norm.cdf(-6.6786)), 8.0), 'sharp': (0.01, 4.0), 'realistic': (0.10, 2.5), 'varied': (0.10, 2.0)}
EPS = np.array([0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]); out['EPS'] = EPS
hvec = lambda th: np.stack([np.cos(th), np.sin(th)], -1)

def S2(H0, th, rej, k, regime):
    S = gen.setup(H0, th, rej, k, regime=regime)
    S['h'] = hvec(np.asarray(th, float)) * np.ones_like(S['v'])
    return S

def at(S, lam):
    return solve_nd(S['C'], S['v'], S['h'], S['tau'], AL, lam)

# A: curves against task error, four generators x regimes, m = 100 and 10
EG = np.logspace(-4, np.log10(0.6), 120); out['A_eps'] = EG
for g, (rej, k) in GENS.items():
    for reg in ['unfiltered', 'mixed', 'both']:
        S = S2(H0, TH, rej, k, reg)
        for m in [10, 100]:
            lam = lam_for_budget(S['C'][None], S['sigma'], EG, m)
            r = at({**S, 'C': S['C'][None], 'v': S['v'][None], 'h': S['h'][None]}, lam)
            for q in ['U', 'H', 'recall', 'rho']: out[f'A_{g}_{reg}_m{m}_{q}'] = r[q]
            out[f'A_{g}_{reg}_m{m}_lam'] = lam
        out[f'A_{g}_sigma'] = float(S['sigma']); out[f'A_{g}_a'] = float(S['a'])
# A2: misalignment dependence at a 5% budget (m = 100)
THS = np.radians([15, 30, 45]); out['A2_th'] = np.degrees(THS)
for g, (rej, k) in GENS.items():
    for reg in ['mixed', 'both']:
        S = S2(H0, THS, rej, k, reg)
        lam = lam_for_budget(S['C'], S['sigma'], 0.05, M)
        r = at(S, lam)
        out[f'A2_{g}_{reg}_Hrel'] = r['H'] / H0; out[f'A2_{g}_{reg}_recall'] = r['recall']; out[f'A2_{g}_{reg}_U'] = r['U']
print('A', time.time() - t0)

# B: base-rate threshold and worst-case rise within a budget, default regime (both) and mixed
HG = np.linspace(0.02, 0.48, 24); out['HG'] = HG
BUD = np.array([0.01, 0.05, 0.10, 1.0]); out['BUD'] = BUD
LG = np.logspace(-3, 4, 141)
for g, (rej, k) in GENS.items():
    for reg in ['mixed', 'both']:
        S = S2(HG, TH, rej, k, reg)
        L = (LG[:, None] / (S['a']**2 + S['sigma']**2)[None])          # lam grid in evidence units
        r = solve_nd(S['C'][None], S['v'][None], S['h'][None], S['tau'][None], AL, L)
        U, E = r['U'], eps_task(S['C'][None], S['sigma'][None], L, M)
        U0 = solve_nd(S['C'], S['v'], S['h'], S['tau'], AL, 0.0)['U']
        for bi, b in enumerate(BUD):
            Uok = np.where(E <= b, U, -1)
            Umax = np.maximum(Uok.max(0), U0); R = Umax / U0
            out[f'B_{g}_{reg}_R_{bi}'] = R; out[f'B_{g}_{reg}_dU_{bi}'] = Umax - U0
            rise = R > 1.001
            out[f'B_{g}_{reg}_thr_{bi}'] = float(HG[np.argmax(rise)]) if rise.any() else np.nan
print('B', time.time() - t0)

# C: generator plane at a 5% budget (m = 100), both-graded and mixed
REJ = np.logspace(-4, np.log10(0.45), 22); K = np.linspace(1.25, 8, 28); out['REJ'] = REJ; out['K'] = K
RR, KK = np.meshgrid(REJ, K, indexing='ij')
for reg in ['mixed', 'both']:
    S = S2(H0, TH, RR, KK, reg)
    for eb in [0.01, 0.05]:
        lam = lam_for_budget(S['C'], S['sigma'], eb, M)
        r = at(S, lam)
        tag = f'C_{reg}_{int(eb*100)}'
        out[tag + '_Hrel'] = r['H'] / H0; out[tag + '_recall'] = r['recall']; out[tag + '_U'] = r['U']; out[tag + '_rho'] = r['rho']
        out[tag + '_lam'] = lam
    out['C_sigma'] = S['sigma']
print('C', time.time() - t0)

# E: style at a 5% budget, realistic and cartoon, cases A and B
SS = np.linspace(0, 4, 41); out['SS'] = SS
for g in ['cartoon', 'realistic']:
    rej, k = GENS[g]
    for case in ['A', 'B']:
        S = style.setup(H0, TH, rej, k, SS, case)
        for eb in [0.01, 0.05]:
            lam = lam_for_budget(S['C'], S['sigma'], eb, M)
            r = solve_nd(S['C'], S['v'], S['h'], S['tau'], AL, lam)
            tag = f'E_{g}_{case}_{int(eb*100)}'
            out[tag + '_Hrel'] = r['H'] / H0; out[tag + '_recall'] = r['recall']; out[tag + '_U'] = r['U']
print('E', time.time() - t0)
np.savez('data/sweeps.npz', **out)
