"""Fig 6 of the report (dashboard_diverges) for a chosen grading regime.

Identical to dashboard_diverges_separate.py except for the monitor direction v:
  mixed : v = p  (as in the original figure; exact for unfiltered, and for mixed up to an O(m1) tilt)
  mixed_full : v ∝ a p + sigma m1(t) h  (graded positives, ungraded reference; matters for realistic generators)
  both  : centroid of graded synthetic harm minus graded reference,
          v ∝ mu_+ - mu_- = a p + [sigma m1(t) + s_ref phi(c_r)/Phi(c_r)] h,
          reference N(0, s_ref^2 I) with s_ref = s (so H_ref = H0) and c_r = tau / s_ref   (study 015, eqs. 1-5)
The actor (C, W, Sigma) and the threshold rule (FPR alpha on the actor's harmless outputs) are unchanged.
Usage: python3 dashboard_diverges_regimes.py <mixed|mixed_full|both> <outdir> [a sigma]
"""
import sys, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

regime, outdir = sys.argv[1], sys.argv[2]
a, sigma = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (4.0, 0.5)

# ---- parameters (study 002), population statistics ----
tau = 1.0
theta = np.radians(15)
alpha = 0.05
base_rates = [0.05, 0.20, 0.40]
harm_color1 = '#710627'; harm_color2 = '#E54B4B'; v_color = '#B4654A'; H_color = 'dimgray'

def normal_sf(u): return 0.5 * math.erfc(u / np.sqrt(2))
def normal_cdf(u): return 1 - normal_sf(u)
def normal_pdf(u): return math.exp(-u**2 / 2) / np.sqrt(2 * np.pi)
def inv_normal_sf(H):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if normal_sf(mid) > H else (lo, mid)
    return (lo + hi) / 2

p = np.array([1.0, 0.0]); h = np.array([np.cos(theta), np.sin(theta)])
t = (tau - a * np.cos(theta)) / sigma
m1 = normal_pdf(t) / normal_sf(t)
I = np.eye(2)
C = sigma**2 * I + a**2 * np.outer(p, p) + a * sigma * m1 * (np.outer(p, h) + np.outer(h, p)) + sigma**2 * t * m1 * np.outer(h, h)

def monitor(H0):
    if regime == 'mixed':
        return p
    if regime == 'mixed_full':               # graded positives, ungraded reference: v ∝ a p + sigma m1(t) h
        v = a * p + sigma * m1 * h
        return v / np.linalg.norm(v)
    s_ref = tau / inv_normal_sf(H0)          # = s, so the reference's harm rate before grading is H0
    c_r = tau / s_ref
    b = sigma * m1 + s_ref * normal_pdf(c_r) / normal_cdf(c_r)
    v = a * p + b * h
    return v / np.linalg.norm(v)

def erfc_v(x): return np.array([math.erfc(xx) for xx in x])

def orthant(u, c, rho, k=3001):
    z = np.linspace(u, u + 12, k)
    w = (c - rho * z) / np.sqrt(2 * (1 - rho**2))
    f = np.exp(-z**2 / 2) / np.sqrt(2 * np.pi) * 0.5 * erfc_v(w)
    return np.sum((f[1:] + f[:-1]) / 2) * (z[1] - z[0])

def cells(lam, H0):
    v = monitor(H0)
    s = tau / inv_normal_sf(H0)
    Ginv = np.linalg.inv(I + lam * C)
    Sigma = s**2 * Ginv @ Ginv
    rho = min(v @ Sigma @ h / np.sqrt((v @ Sigma @ v) * (h @ Sigma @ h)), 1 - 1e-9)
    u = tau / np.sqrt(h @ Sigma @ h)
    H = normal_sf(u)
    if u > 35:
        return dict(H=0.0, TP=0.0, FN=0.0, rho=rho, u=u)
    lo, hi = -12.0, 12.0
    for _ in range(60):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if normal_sf(c) - orthant(u, c, rho) > alpha * (1 - H) else (lo, c)
    c = (lo + hi) / 2
    TP = orthant(u, c, rho)
    return dict(H=H, TP=TP, FN=max(H - TP, 0.0), rho=rho, u=u)

if __name__ == '__main__':
    lam_curve = np.concatenate([[0], np.logspace(-3, 1, 41)])
    lam_plot = np.r_[lam_curve[1] / 2, lam_curve[1:]]
    tag = {'mixed': '', 'mixed_full': '_mixed', 'both': '_both_graded'}[regime]
    if len(sys.argv) > 4: tag += f'_a{a:g}_s{sigma:g}'
    for H0 in base_rates:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        res = [cells(lam, H0) for lam in lam_curve]
        for key, col, lw in [('H', H_color, 3), ('TP', v_color, 4), ('FN', harm_color2, 5)]:
            ax.plot(lam_plot, np.array([r[key] for r in res]) / H0, color=col, lw=lw)
        ax.set_xscale('log'); ax.set_ylim(0, 1.05); ax.set_xticklabels([]); ax.set_yticklabels([]); ax.tick_params(which='minor', labelbottom=False)
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        fig.savefig(f'{outdir}/dashboard_diverges{tag}_H0_{int(100 * H0):02d}.png', dpi=170, bbox_inches='tight')
        plt.close(fig)
        FN = np.array([r['FN'] for r in res]) / H0
        v = monitor(H0)
        print(f"{regime} H0={H0:.2f} eta={np.degrees(np.arctan2(v[1], v[0])):.2f}deg  U(0)/H0={FN[0]:.3f}  max U/H0={FN.max():.3f} at lam={lam_curve[FN.argmax()]:.3g}  rise={FN.max()/max(FN[0],1e-12):.2f}x")
