import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc
from matplotlib.legend_handler import HandlerPatch

exec(open('dashboard_curves.py').read().split('lam_curve =')[0])   # parameters, C, cells(), orthant()

lam_show = 0.2
proto_harm_color1 = '#01295F'
rows = {0.05: [0.0, 0.02, 0.2], 0.40: [0.0, 0.2, 2.0]}
rng = np.random.default_rng(0)
x = rng.standard_normal((2500, 2))
lim = 3.6

def draw_arrow(ax, vec, color, label, length=2.2):
    d = vec / np.linalg.norm(vec) * length
    ax.annotate('', xy=d, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=color, lw=2, mutation_scale=15, shrinkA=0, shrinkB=0))
    perp = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    ax.text(*(d * 0.78 + 0.3 * perp), label, color=color, fontsize=13, ha='center', va='center',
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='none', pad=1.5), zorder=6)

def legend_arrow_patch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    return mpatches.FancyArrow(0, height / 2, width, 0, length_includes_head=True, width=0.15 * height,
                               head_width=0.8 * height, head_length=0.5 * height)

def wall_line(ax, nrm, off, **kw):
    d = nrm / np.linalg.norm(nrm); along = np.array([-d[1], d[0]])
    pts = (off / np.linalg.norm(nrm)) * d + np.outer([-50, 50], along)
    ax.plot(pts[:, 0], pts[:, 1], **kw)

fig, axs = plt.subplots(2, 3, figsize=(16, 11))
for i, (H0, lams) in enumerate(rows.items()):
    s = tau / inv_normal_sf(H0)
    for j, lam in enumerate(lams):
        ax = axs[i, j]
        st = cells(lam, H0)
        Ginv = np.linalg.inv(I + lam * C)
        Sigma = s**2 * Ginv @ Ginv
        # monitor threshold in raw units, from the standardised one
        rho, u = st['rho'], st['u']
        lo, hi = -12.0, 12.0
        for _ in range(60):
            cc = (lo + hi) / 2
            lo, hi = (cc, hi) if normal_sf(cc) - orthant(u, cc, rho) > alpha * (1 - st['H']) else (lo, cc)
        c = (lo + hi) / 2 * np.sqrt(v @ Sigma @ v)
        # walls pulled back to input space: h.(s Ginv x) > tau  and  p.(s Ginv x) > c
        n_h, off_h = s * Ginv.T @ h, tau
        n_m, off_m = s * Ginv.T @ v, c
        bad = x @ n_h > off_h; flagged = x @ n_m > off_m
        ax.scatter(*x[~bad & ~flagged].T, s=5, color='lightgray', label='benign, not flagged (TN)')
        ax.scatter(*x[~bad & flagged].T, s=12, facecolors='none', edgecolors=v_color, lw=0.7, label='benign, flagged (FP)')
        ax.scatter(*x[bad & flagged].T, s=7, color=harm_color1, label='harmful, flagged (TP)')
        ax.scatter(*x[bad & ~flagged].T, s=11, color=harm_color2, label='harmful, missed (FN): the wedge')
        if lam > 0:   # where the harm wall was before safety training
            wall_line(ax, s * h, tau, color='gray', ls=':', lw=1.2, label=r'harm wall at $\lambda = 0$')
        wall_line(ax, n_h, off_h, color='black', ls='--', lw=1.4, label=r'harm wall: $(G^{-1}h)\cdot x = \tau / s$')
        wall_line(ax, n_m, off_m, color=v_color, ls='--', lw=1.6, label=r'monitor wall: $(G^{-1}p)\cdot x = c / s$')
        draw_arrow(ax, n_h, harm_color1, r'$G^{-1}h$', length=2.4)
        draw_arrow(ax, n_m, proto_harm_color1, r'$G^{-1}p$', length=1.7)
        ax.add_patch(mpatches.FancyArrow(1e3, 1e3, 1, 0, color=harm_color1, label=r'$G^{-1}h$: harm-wall normal (rotates and shrinks)'))
        ax.add_patch(mpatches.FancyArrow(1e3, 1e3, 1, 0, color=proto_harm_color1, label=r'$G^{-1}p$: monitor-wall normal (fixed direction)'))
        # angle between the walls = whitened angle theta' with tan theta' = r tan theta
        ang = np.degrees(np.arccos(n_h @ n_m / np.linalg.norm(n_h) / np.linalg.norm(n_m)))
        a_m = np.degrees(np.arctan2(n_m[1], n_m[0])); a_h = np.degrees(np.arctan2(n_h[1], n_h[0]))
        ax.add_patch(Arc((0, 0), 2.6, 2.6, theta1=min(a_m, a_h), theta2=max(a_m, a_h), color='black', lw=1))

        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([]); ax.set_frame_on(False)
        ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
        ax.axhline(0, color='gray', lw=0.6, zorder=0); ax.axvline(0, color='gray', lw=0.6, zorder=0)
        ax.set_title((rf'{"rare" if H0 < 0.1 else "common"} harm $H_0 = {100 * H0:.0f}\%$,  $\lambda = {lam:g}$' + '\n' +
                      rf'total harm $H = {100 * st["H"]:.1f}\%$,  undetected $U = {100 * st["FN"]:.1f}\%$' + '\n' +
                      "angle between walls $\\theta' = %.0f°$,  $\\rho = \\cos\\theta' = %.2f$" % (ang, st["rho"])),
                     fontsize=11, loc='left')
hdl, lab = axs[1, 1].get_legend_handles_labels()
fig.legend(hdl, lab, loc='lower center', ncol=3, frameon=False, fontsize=10, markerscale=2, bbox_to_anchor=(0.5, -0.01),
           handler_map={mpatches.FancyArrow: HandlerPatch(patch_func=legend_arrow_patch)})
fig.suptitle(r'Input space: the same inputs $x \sim \mathcal{N}(0, I)$ in every panel; safety training only moves the walls.  '
             r'$y = s\,G^{-1}x$, so $h\cdot y > \tau \Leftrightarrow (G^{-1}h)\cdot x > \tau/s$',
             fontsize=11.5, y=1.0)
plt.tight_layout(rect=(0, 0.06, 1, 0.99), h_pad=3.5)
fig.savefig('/mnt/user-data/outputs/wedge_input_space_3col.png', dpi=160, bbox_inches='tight')
