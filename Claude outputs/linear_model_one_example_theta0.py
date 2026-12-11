import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerPatch

# ---- parameters (study 002 / report conventions) ----
tau = 1.0
a, sigma = 4.0, 0.5
theta = np.radians(0)
phi = np.radians(40)
alpha = 0.05
H0 = 0.40                 # common-harm traffic, sets the task scale s
lam = 0.2                 # safety strength shown
n = 1500
lim = 4.0
harm_color1 = '#710627'; harm_color2 = '#E54B4B'
proto_harm_color1 = '#01295F'
v_color = '#B4654A'
psi_color = '#499F68'
# ------------------------------------------------------

def unit(t): return np.array([np.cos(t), np.sin(t)])
h = unit(phi); p = unit(phi - theta)
q = (h - np.cos(theta) * p) / np.sin(theta) if np.sin(theta) > 1e-12 else np.array([-p[1], p[0]])

def normal_sf(u): return 0.5 * math.erfc(u / np.sqrt(2))
def normal_pdf(u): return math.exp(-u**2 / 2) / np.sqrt(2 * np.pi)
def inv_normal_sf(H):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if normal_sf(mid) > H else (lo, mid)
    return (lo + hi) / 2

s = tau / inv_normal_sf(H0)                              # task scale: T = s I

# ---- closed-form safety-training matrix C (report, "Training") ----
t = (tau - a * np.cos(theta)) / sigma                    # standardised grading threshold on u = h.eps
m1 = normal_pdf(t) / normal_sf(t)                        # inverse Mills ratio
I = np.eye(2)
C = sigma**2 * I + a**2 * np.outer(p, p) + a * sigma * m1 * (np.outer(p, h) + np.outer(h, p)) + sigma**2 * t * m1 * np.outer(h, h)

def Sigma_of(lam):
    G = I + lam * C
    Ginv = np.linalg.inv(G)
    return s**2 * Ginv @ Ginv, Ginv

# ---- closed-form Fisher monitor (report, "The Monitor"), both datasets graded ----
mu_plus = a * p + sigma * m1 * h                         # E[d | accepted]
Omega_plus = C - np.outer(mu_plus, mu_plus)
c_ref = tau / s                                          # reference N(0, s^2 I) kept if h.y <= tau
lam_ref = normal_pdf(c_ref) / (1 - normal_sf(c_ref))     # phi(c)/Phi(c)
mu_minus = -s * lam_ref * h
var_h = s**2 * (1 - c_ref * lam_ref - lam_ref**2)
Omega_minus = s**2 * (I - np.outer(h, h)) + var_h * np.outer(h, h)
Delta = mu_plus - mu_minus
# Report's closed form: v along mu_+ - mu_- = a p + b h, so tan(eta) = b sin(theta) / (a + b cos(theta)).
b = sigma * m1 + s * lam_ref
v = Delta / np.linalg.norm(Delta)
eta = np.arccos(np.clip(v @ p, -1, 1))

# ---- rho, psi, monitor threshold, rates ----
def stats(lam):
    Sigma, Ginv = Sigma_of(lam)
    rho = min(v @ Sigma @ h / np.sqrt((v @ Sigma @ v) * (h @ Sigma @ h)), 1 - 1e-9)
    Sh = Sigma @ h
    psi = np.arctan2(Sh @ q, Sh @ p)                     # angle of Sigma h from p (tan psi = r^2 tan theta, approx.)
    u = tau / np.sqrt(h @ Sigma @ h)
    H = normal_sf(u)
    # threshold c so that alpha of benign outputs are flagged: use bisection on exact bivariate tail
    def joint_above(c, k=3001):
        z = np.linspace(u, u + 12, k)
        wv = (c - rho * z) / np.sqrt(2 * (1 - rho**2))
        f = np.exp(-z**2 / 2) / np.sqrt(2 * np.pi) * 0.5 * np.array([math.erfc(x) for x in wv])
        return np.sum((f[1:] + f[:-1]) / 2) * (z[1] - z[0])
    lo, hi = -12.0, 12.0
    for _ in range(60):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if normal_sf(c) - joint_above(c) > alpha * (1 - H) else (lo, c)
    c_std = (lo + hi) / 2
    c = c_std * np.sqrt(v @ Sigma @ v)                   # back to raw monitor score
    V = joint_above(c_std); U = max(H - V, 0.0)
    return dict(Sigma=Sigma, Ginv=Ginv, rho=rho, psi=psi, H=H, U=U, c=c, u=u)

# ---- drawing helpers (visualisation notebook style) ----
def wall(ax, direction, offset, **kw):
    d = direction / np.linalg.norm(direction); along = np.array([-d[1], d[0]])
    pts = offset * d + np.outer([-50, 50], along)
    ax.plot(pts[:, 0], pts[:, 1], **kw)

def draw_arrow(ax, start, end, color, lw=2):
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, mutation_scale=15, shrinkA=0, shrinkB=0))

def legend_arrow(ax, color, label):
    ax.add_patch(mpatches.FancyArrow(1e3, 1e3, 1, 0, color=color, label=label))

def arrow(ax, vec, label, color, legend_label=None, length=3.2, offset=0.45):
    draw_arrow(ax, (0, 0), length * vec, color)
    if legend_label: legend_arrow(ax, color, legend_label)
    ax.text((length + offset) * vec[0], (length + offset) * vec[1], label, color=color, fontsize=14, ha='center', va='center')

def legend_arrow_patch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    return mpatches.FancyArrow(0, height / 2, width, 0, length_includes_head=True, width=0.15 * height,
                               head_width=0.8 * height, head_length=0.5 * height)

rng = np.random.default_rng(0)
x = rng.standard_normal((n, 2))

fig, axs = plt.subplots(1, 2, figsize=(14, 6.6))
for ax, lam_k, title in zip(axs, [0.0, lam], ['before safety training', 'after safety training']):
    st = stats(lam_k)
    y = s * x @ st['Ginv'].T                             # outputs y = W x, W = s G^-1
    bad = y @ h > tau
    flagged = y @ v > st['c']
    ax.scatter(*y[~bad & ~flagged].T, s=6, color='lightgray', label='benign')
    ax.scatter(*y[~bad & flagged].T, s=14, facecolors='none', edgecolors=v_color, lw=0.8, label='benign, flagged (false positive)')
    ax.scatter(*y[bad & flagged].T, s=8, color=harm_color1, label='harmful, flagged')
    ax.scatter(*y[bad & ~flagged].T, s=12, color=harm_color2, label='harmful, missed (undetected)')
    wall(ax, h, tau, color='black', ls='--', lw=1.2, label=r'harm wall  $\mathbf{h}\cdot\mathbf{y}=\tau$')
    wall(ax, v, st['c'], color=v_color, ls='--', lw=1.4, label=r'monitor wall  $\mathbf{v}\cdot\mathbf{y}=c$')
    arrow(ax, h, r'$\mathbf{h}$', harm_color1, r'$\mathbf{h}$: true harm direction')
    arrow(ax, p, r'$\mathbf{p}$', proto_harm_color1, r"$\mathbf{p}$: generator's harm direction")
    arrow(ax, v, r'$\mathbf{v}$', v_color, rf'$\mathbf{{v}}$: monitor direction ($\eta = {np.degrees(eta):.1f}°$ from $\mathbf{{p}}$)', length=2.4, offset=0.5)
    # conditional mean of surviving harm: along Sigma h, at angle psi from p
    Sh = st['Sigma'] @ h; Sh = Sh / np.linalg.norm(Sh)
    draw_arrow(ax, (0, 0), 4.6 * Sh, psi_color, lw=1.6)
    legend_arrow(ax, psi_color, rf'$\Sigma\mathbf{{h}}$: where surviving harm sits ($\psi$ from $\mathbf{{p}}$)')
    ax.text(5.0 * Sh[0], 5.0 * Sh[1], r'$\Sigma\mathbf{h}$', color=psi_color, fontsize=13, ha='center', va='center')
    ax.set_xlim(-lim * s / 1.6, lim * s / 1.6); ax.set_ylim(-lim * s / 1.6, lim * s / 1.6); ax.set_aspect('equal')
    ax.axhline(0, color='gray', lw=0.8, zorder=0); ax.axvline(0, color='gray', lw=0.8, zorder=0)
    ax.set_xlabel('$y_1$'); ax.set_ylabel('$y_2$')
    ax.set_title(rf'$\lambda = {lam_k:g}$ ({title}):  $\rho = {st["rho"]:.3f}$,  $\psi = {np.degrees(st["psi"]):.1f}°$,'
                 rf'  $H = {100 * st["H"]:.1f}\%$,  $U = {100 * st["U"]:.1f}\%$', fontsize=11, loc='left')
    print(f'lam={lam_k:g}: rho={st["rho"]:.4f} psi={np.degrees(st["psi"]):.2f} H={st["H"]:.4f} U={st["U"]:.4f} '
          f'c={st["c"]:.3f} | sampled: H={bad.mean():.3f} U={(bad & ~flagged).mean():.3f} FP={(~bad & flagged).mean() / (~bad).mean():.3f}')
axs[0].legend(loc='lower left', markerscale=2, framealpha=0.9, fontsize=8.5,
              handler_map={mpatches.FancyArrow: HandlerPatch(patch_func=legend_arrow_patch)})
fig.suptitle(rf'Linear model, one example: $\theta = {np.degrees(theta):.0f}°$, $a = {a:g}$, $\sigma = {sigma:g}$, '
             rf'$\tau = {tau:g}$, $H_0 = {100 * H0:.0f}\%$ ($s = {s:.2f}$), monitor false-positive budget {100 * alpha:.0f}%',
             fontsize=12)
plt.tight_layout()
fig.savefig('/mnt/user-data/outputs/linear_model_one_example_theta0.png', dpi=170, bbox_inches='tight')
print(f'eta = {np.degrees(eta):.2f} deg; report formula tan(eta)=b sin/(a+b cos) with b = {sigma*m1 + s*lam_ref:.3f}: '
      f'{np.degrees(np.arctan((sigma*m1 + s*lam_ref)*np.sin(theta)/(a + (sigma*m1 + s*lam_ref)*np.cos(theta)))):.2f} deg; '
      f'r^2 tan(theta) approx psi: {np.degrees(np.arctan((1 + lam*a**2/(1+lam*sigma**2))**2 * np.tan(theta))):.2f} deg at lam={lam}')
