"""Finite, separate samples for safety training and the monitor (Fig. 6 setting, H0 = 40%).
Safety data: n_s synthetic examples d ~ N(a p, sigma^2 I_D), graded harmful (h.d > tau); C_hat = mean d d^T.
Monitor: positives = graded-harmful synthetic examples, negatives = n_r reference outputs z ~ N(0, I_D) graded benign;
v_hat = normalised centroid difference.  Arms: 'independent' (monitor positives are a fresh sample) and 'shared'
(monitor positives are the safety sample itself).  Actor W = (I + lam C_hat)^{-1}; outputs evaluated exactly
(population traffic) with the threshold at 5% FPR on the actor's harmless outputs, recalibrated at every lam."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '/home/claude/thr')
from actmon import dashboard as dsh
from scipy.special import ndtri, log_ndtr
a, sigma, th, alpha = 4.0, 0.5, np.radians(15), 0.05
def dash(C, v, h, tau, lam):
    D = len(h); out = []
    ev, Q = np.linalg.eigh(C)
    for l in lam:
        g = 1.0 / (1.0 + l * ev); Sig = (Q * g**2) @ Q.T        # (I + lam C)^{-2}
        shh, svv, svh = h @ Sig @ h, v @ Sig @ v, v @ Sig @ h
        out.append((np.sqrt(shh), svh / np.sqrt(shh * svv)))
    sz, rho = np.array(out).T; zt = tau / sz
    c = dsh.threshold(zt, rho, alpha); r = np.sqrt(1 - rho**2)
    return np.exp(log_ndtr(-zt)), np.exp(dsh.tail_joint(zt, c / r, -rho / r)), rho
def run(H0, D, n_s, n_m, n_r, seed, lam):
    rng = np.random.default_rng(seed); tau = ndtri(1 - H0)
    p = np.zeros(D); p[0] = 1; h = np.zeros(D); h[0], h[1] = np.cos(th), np.sin(th)
    def synth(n):
        d = a * p + sigma * rng.standard_normal((n, D)); return d[d @ h > tau]
    ds = synth(n_s); C = ds.T @ ds / len(ds)
    z = rng.standard_normal((n_r, D)); z = z[z @ h <= tau]
    res = {}
    for arm, pos in (('independent', synth(n_m)), ('shared', ds)):
        v = pos.mean(0) - z.mean(0); v /= np.linalg.norm(v)
        H, U, rho = dash(C, v, h, tau, lam); res[arm] = (H, U, rho)
    return res
if __name__ == '__main__':
    lam = np.r_[0, np.geomspace(1e-3, 10, 60)]; H0 = 0.4
    p = dsh.path(lam, H0=H0, a=a, sigma=sigma, theta_deg=15, alpha=alpha, regime='both', s_ref=1.0)
    Up = p['U'] / H0; i = Up.argmax(); print(f'population: U/H0 {Up[0]:.3f} -> {Up[i]:.3f} @ {lam[i]:.2g}')
    for D, n in [(20, 100), (50, 200), (50, 1000), (100, 300)]:
        R = [run(H0, D, n, n, n, s, lam) for s in range(30)]
        for arm in ('independent', 'shared'):
            U = np.array([r[arm][1] for r in R]) / H0
            ratio = U.max(1) / U[:, 0]
            print(f'D={D:3d} n={n:5d} {arm:11s}: U0/H0 med {np.median(U[:,0]):.3f}, peak med {np.median(U.max(1)):.3f}, rise x{np.median(ratio):.2f} [{np.percentile(ratio,10):.2f},{np.percentile(ratio,90):.2f}], seeds with rise {np.mean(ratio>1.05):.0%}')
