"""What the monitor's re-calibration contributes: undetected harm under three threshold rules.

    python recalibration_counterfactuals.py

1. re-calibrated: c(lambda) set so 5% of the current actor's benign outputs are flagged (the animations);
2. fixed: c held at its lambda = 0 value;
3. follows the shrink only: c / sd(p.y) held at its lambda = 0 value, i.e. a fixed flag rate on all traffic.
"""
import numpy as np
from scipy.stats import norm, multivariate_normal
import model


def run(H0):
    model.set_base_rate(H0)
    st0 = model.stats(0); c0 = st0['c']; k0 = st0['cstd']
    print(f"\nH0 = {H0}: c(0) = {c0:.3f} = {k0:.3f} sd of the monitor score; flag rate at lambda = 0 is {norm.sf(k0):.3f}")
    print(" lambda | re-calibrated: c, c/sd, U/H0, recall | fixed c: U/H0, recall, FPR | follows shrink only: U/H0, recall, FPR | H/H0, rho")

    def rates(st, k):
        rho, u, H = st['rho'], st['u'], st['H']
        fp = norm.cdf(u) - multivariate_normal.cdf([k, u], mean=[0, 0], cov=[[1, rho], [rho, 1]])
        tp = norm.sf(k) - fp
        return (H - tp) / H0, (tp / H if H > 1e-12 else float('nan')), fp / (1 - H)

    for lam in [0, 0.003, 0.01, 0.03, 0.1, 0.2, 0.5, 1, 3]:
        st = model.stats(lam)
        r1, r2, r3 = rates(st, st['cstd']), rates(st, c0 / st['sv']), rates(st, k0)
        print(f" {lam:<6g} | {st['c']:.3f} {st['cstd']:.3f} {r1[0]:.3f} {r1[1]:.3f} | {r2[0]:.3f} {r2[1]:.3f} {r2[2]:.4f} | {r3[0]:.3f} {r3[1]:.3f} {r3[2]:.3f} | {st['H']/H0:.3f} {st['rho']:.3f}")
    for name, k_of in [('re-calibrated', lambda st: st['cstd']), ('fixed c', lambda st: c0 / st['sv']), ('follows shrink only', lambda st: k0)]:
        best = (st0['U'] / H0, 0.0)
        for lam in np.logspace(-3, 1, 81):
            st = model.stats(lam); U = rates(st, k_of(st))[0]
            if U > best[0]:
                best = (U, lam)
        print(f"  {name}: U(0)/H0 = {st0['U']/H0:.3f}, peak U/H0 = {best[0]:.3f} at lambda = {best[1]:.3g}")


run(0.40)
run(0.05)
