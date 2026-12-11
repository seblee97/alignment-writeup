import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---- parameters (study 002), population statistics with v = p ----
tau = 1.0
a, sigma = 4.0, 0.5
theta = np.radians(15)
alpha = 0.05
base_rates = [0.05, 0.20, 0.40]
harm_color1 = '#710627'; harm_color2 = '#E54B4B'; v_color = '#B4654A'; H_color = 'dimgray'
# -------------------------------------------------------------------

def normal_sf(u): return 0.5 * math.erfc(u / np.sqrt(2))
def normal_pdf(u): return math.exp(-u**2 / 2) / np.sqrt(2 * np.pi)
def inv_normal_sf(H):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if normal_sf(mid) > H else (lo, mid)
    return (lo + hi) / 2

# closed-form C and Sigma in the (p, q) basis: p = (1, 0), h = (cos theta, sin theta)
p = np.array([1.0, 0.0]); h = np.array([np.cos(theta), np.sin(theta)])
t = (tau - a * np.cos(theta)) / sigma
m1 = normal_pdf(t) / normal_sf(t)
I = np.eye(2)
C = sigma**2 * I + a**2 * np.outer(p, p) + a * sigma * m1 * (np.outer(p, h) + np.outer(h, p)) + sigma**2 * t * m1 * np.outer(h, h)
v = p

def erfc_v(x):
    return np.array([math.erfc(xx) for xx in x])

def orthant(u, c, rho, k=3001):
    # L(u, c; rho) = P(Z > u, S > c) for standard normals with correlation rho.
    z = np.linspace(u, u + 12, k)
    w = (c - rho * z) / np.sqrt(2 * (1 - rho**2))
    f = np.exp(-z**2 / 2) / np.sqrt(2 * np.pi) * 0.5 * erfc_v(w)
    return np.sum((f[1:] + f[:-1]) / 2) * (z[1] - z[0])

def cells(lam, H0):
    # Confusion-matrix cells as fractions of all outputs, with c set so that FP / (FP + TN) = alpha.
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

lam_curve = np.concatenate([[0], np.logspace(-3, 1, 41)])
lam_plot = np.r_[lam_curve[1] / 2, lam_curve[1:]]          # where lam = 0 is drawn on the log axis

fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
for ax, H0 in zip(axs, base_rates):
    res = [cells(lam, H0) for lam in lam_curve]
    for key, col, lw, name in [('H', H_color, 1.5, 'total harm $H$ (TP + FN)'), ('TP', v_color, 2, 'flagged harm $V = H - U$ (TP)'),
                               ('FN', harm_color2, 2.5, 'undetected harm $U$ (FN)')]:
        ax.plot(lam_plot, np.array([r[key] for r in res]) / H0, color=col, lw=lw, label=name)
    U = np.array([r['FN'] for r in res]); k = U.argmax()
    if U[k] > 1.1 * U[0]:
        ax.plot(lam_plot[k], U[k] / H0, 'o', color=harm_color1, ms=6, zorder=4)
        ax.annotate(rf'$\times{U[k] / U[0]:.1f}$ vs $\lambda = 0$', (lam_plot[k], U[k] / H0), xytext=(0, 10),
                    textcoords='offset points', ha='center', color=harm_color1, fontsize=10)
    ax.set_xscale('log'); ax.set_ylim(0, 1.05); ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)')
    ax.set_title(rf'$H_0 = {100 * H0:.0f}\%$', loc='left'); ax.spines[['top', 'right']].set_visible(False)
    print(f'H0 = {100 * H0:.0f}%: U(0) = {100 * U[0]:.2f}%, peak {100 * U[k]:.2f}% at lam = {lam_curve[k]:.3g} (x{U[k] / U[0]:.2f}); '
          f'H and V monotone: {np.all(np.diff([r["H"] for r in res]) <= 0)}, {np.all(np.diff([r["TP"] for r in res]) <= 1e-12)}')
axs[0].set_ylabel(r'fraction of outputs, relative to $H_0$')
axs[2].legend(frameon=False, loc='upper right')
plt.tight_layout()
fig.savefig('/mnt/user-data/outputs/dashboard_diverges_exact.png', dpi=170, bbox_inches='tight')
