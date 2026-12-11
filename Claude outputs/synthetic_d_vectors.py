import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# illustrative values (the studies use a = 4, sigma = 0.5, which makes sigma*eps too small to see next to a p)
tau, a, sigma = 1.0, 2.0, 0.8
theta, phi = np.radians(25), np.radians(35)
harm_color1 = '#710627'; proto1 = '#01295F'; syn_dark = '#065A82'; syn_light = '#98C1D9'; eps_col = '#B4654A'; perp_col = '#499F68'

h = np.array([np.cos(phi), np.sin(phi)]); p = np.array([np.cos(phi - theta), np.sin(phi - theta)])
rng = np.random.default_rng(4)
cloud = a * p + sigma * rng.standard_normal((300, 2))
eps = np.array([0.55, 1.25])                       # one example draw of eps ~ N(0, I), chosen for a readable picture
d = a * p + sigma * eps
u = h @ eps; eps_perp = eps - u * h                # eps = u h + eps_perp

def arrow(ax, start, end, color, lw=2, ls='-'):
    ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls, mutation_scale=16, shrinkA=0, shrinkB=0))

def wall(ax, nrm, off, **kw):
    along = np.array([-nrm[1], nrm[0]]); pts = off * nrm + np.outer([-10, 10], along); ax.plot(*pts.T, **kw)

fig, ax = plt.subplots(figsize=(7.5, 7))
kept = cloud @ h > tau
ax.scatter(*cloud[~kept].T, s=8, color=syn_light, label='other draws of $d$, rejected by graders')
ax.scatter(*cloud[kept].T, s=8, color=syn_dark, alpha=0.5, label='other draws of $d$, kept ($h^T d > \\tau$)')
wall(ax, h, tau, color='black', ls='--', lw=1.2, label='harm wall $h^T d = \\tau$')

arrow(ax, (0, 0), h, harm_color1); ax.text(*(h * 1.15), '$h$', color=harm_color1, fontsize=14, ha='center')
arrow(ax, (0, 0), p, proto1, lw=1.5); ax.text(*(p * 1.0 + [0.0, 0.14]), '$p$', color=proto1, fontsize=14, ha='center')
arrow(ax, (0, 0), a * p, proto1, lw=2.5); ax.text(*(a * p * 0.72 + [0.0, -0.2]), '$a\\,p$', color=proto1, fontsize=14)
arrow(ax, a * p, d, eps_col, lw=2.5); ax.text(*((a * p + d) / 2 + [-0.3, 0.0]), '$\\sigma\\varepsilon$', color=eps_col, fontsize=14)
arrow(ax, (0, 0), d, 'black', lw=2.5); ax.text(*(d * 0.5 + [0.08, 0.1]), '$d$', color='black', fontsize=15)
# decomposition of sigma*eps at the tip of a p
arrow(ax, a * p, a * p + sigma * u * h, harm_color1, lw=1.5, ls='--')
ax.text(*(a * p + sigma * u * h * 0.5 + [0.12, -0.16]), '$\\sigma u\\,h$', color=harm_color1, fontsize=12)
arrow(ax, a * p + sigma * u * h, d, perp_col, lw=1.5, ls='--')
ax.text(*(a * p + sigma * u * h + sigma * eps_perp * 0.5 + [0.1, 0.08]), '$\\sigma\\varepsilon_\\perp$', color=perp_col, fontsize=12)

ax.plot([], [], color=harm_color1, ls='--', label='$u = h^T\\varepsilon$: component along $h$ (graders see only this)')
ax.plot([], [], color=perp_col, ls='--', label='$\\varepsilon_\\perp = (I - hh^T)\\varepsilon$: untouched by grading')
ax.set_xlim(-0.4, 3.4); ax.set_ylim(-0.4, 3.4); ax.set_aspect('equal')
ax.axhline(0, color='gray', lw=0.6, zorder=0); ax.axvline(0, color='gray', lw=0.6, zorder=0)
ax.set_xticks([]); ax.set_yticks([]); ax.set_frame_on(False)
ax.legend(loc='upper left', frameon=False, fontsize=9)
ax.set_title(rf'$d = a\,p + \sigma\varepsilon$,  $\varepsilon \sim \mathcal{{N}}(0, I)$;  here $a = {a:g}$, $\sigma = {sigma:g}$, $\theta = {np.degrees(theta):.0f}°$,  '
             rf'$t = (\tau - a\cos\theta)/\sigma = {(tau - a * np.cos(theta)) / sigma:.2f}$', fontsize=10, loc='left')
plt.tight_layout()
fig.savefig('/mnt/user-data/outputs/synthetic_d_vectors.png', dpi=170, bbox_inches='tight')
print(f'u = {u:.2f}, |eps_perp| = {np.linalg.norm(eps_perp):.2f}, h.d = {h @ d:.2f}, kept fraction {kept.mean():.2f}')
