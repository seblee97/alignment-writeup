import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

exec(open('dashboard_curves.py').read().split('lam_curve =')[0])   # parameters, C, v = p, cells(), orthant()

Phi = lambda x: 1 - normal_sf(x)
rows = {0.05: [0.0, 0.02], 0.40: [0.0, 0.2]}
zr = {0.05: np.linspace(-2.5, 4, 1200), 0.40: np.linspace(-11, 13, 1600)}

def pieces(lam, H0):
    zs = zr[H0]
    # Everything the FN integrand needs, in raw units of the harm score z.
    s = tau / inv_normal_sf(H0)
    Ginv = np.linalg.inv(I + lam * C); Sigma = s**2 * Ginv @ Ginv
    sZ = np.sqrt(h @ Sigma @ h); sS = np.sqrt(v @ Sigma @ v)
    rho = min(v @ Sigma @ h / (sZ * sS), 1 - 1e-9); u = tau / sZ; H = normal_sf(u)
    lo, hi = -12.0, 12.0
    for _ in range(60):
        cc = (lo + hi) / 2
        lo, hi = (cc, hi) if normal_sf(cc) - orthant(u, cc, rho) > alpha * (1 - H) else (lo, cc)
    c_std = (lo + hi) / 2; c = c_std * sS
    slope = (v @ Sigma @ h) / (h @ Sigma @ h)                       # m(z) = slope * z
    s_cond = np.sqrt(sS**2 - (v @ Sigma @ h)**2 / (h @ Sigma @ h))  # s_{S|Z}
    bell = np.exp(-(zs / sZ)**2 / 2) / (np.sqrt(2 * np.pi) * sZ)
    miss = np.array([Phi((c - slope * z) / s_cond) for z in zs])
    TP = orthant(u, c_std, rho); FN = max(H - TP, 0.0)
    return dict(bell=bell, miss=miss, H=H, FN=FN, rho=rho, u=u, zstar=c / slope, sZ=sZ)

fig, axs = plt.subplots(2, 2, figsize=(14, 8.5))
for i, (H0, lams) in enumerate(rows.items()):
    ref = pieces(0.0, H0); zs = zr[H0]
    for j, lam in enumerate(lams):
        ax = axs[i, j]; P = pieces(lam, H0)
        past = zs > tau
        # the harmful part of the bell, split into caught (dark) and missed (bright) by the miss curve
        ax.fill_between(zs[past], 0, P['bell'][past] * (1 - P['miss'][past]), color=harm_color1, alpha=0.9, lw=0,
                        label='flagged harm (TP): bell × catch probability')
        ax.fill_between(zs[past], P['bell'][past] * (1 - P['miss'][past]), P['bell'][past], color=harm_color2, alpha=0.9, lw=0,
                        label='undetected harm (FN): bell × miss probability')
        ax.fill_between(zs[~past], 0, P['bell'][~past], color='lightgray', lw=0, label='benign outputs')
        if lam > 0:
            ax.plot(zs, ref['bell'], color='gray', lw=1, ls=':', label=r'bell at $\lambda = 0$')
        ax.plot(zs, P['bell'], color='black', lw=1.5, label=r'bell of harm scores $f_Z(z)$')
        ax.axvline(tau, color='black', ls='--', lw=1.2, label=r'harm wall $z = \tau$')
        ax.set_ylim(0, 1.1 * max(ref['bell'].max(), P['bell'].max())); ax.set_xlim(zs[0], zs[-1])
        ax.spines[['top', 'right']].set_visible(False); ax.set_yticks([])
        # miss curve on a 0..1 axis on the right
        ax2 = ax.twinx(); ax2.set_ylim(0, 1.05); ax2.spines[['top', 'left']].set_visible(False)
        if lam > 0:
            ax2.plot(zs, ref['miss'], color=v_color, lw=1, ls=':', label=r'miss curve at $\lambda = 0$')
        ax2.plot(zs, P['miss'], color=v_color, lw=2.2, label=r'miss probability $\Phi\!\left(\frac{c - m(z)}{s_{S|Z}}\right)$')
        ax2.axvline(P['zstar'], color=v_color, lw=0.8, ls='-.', alpha=0.7)
        ax2.text(P['zstar'] + 0.1, 0.52, r'$z^*$', color=v_color, fontsize=11)
        ax2.set_ylabel('miss probability', color=v_color); ax2.tick_params(axis='y', colors=v_color)
        ax.set_title((f'{"rare" if H0 < 0.1 else "common"} harm $H_0 = {100 * H0:.0f}\\%$,  $\\lambda = {lam:g}$:   '
                      f'$H = {100 * P["H"]:.1f}\\%$,  $U = {100 * P["FN"]:.2f}\\%$,  miss rate $U/H = {100 * P["FN"] / P["H"]:.0f}\\%$,  '
                      f'$\\rho = {P["rho"]:.2f}$'), fontsize=10.5, loc='left')
        ax.set_xlabel(r'harm score $z = \mathbf{h}^T Y$  (raw units; wall fixed at $\tau = 1$)')
handles, labels = [], []
for a in fig.axes:
    for hh, ll in zip(*a.get_legend_handles_labels()):
        if ll not in labels: handles.append(hh); labels.append(ll)
fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
fig.suptitle(r'Undetected harm as an area:  $U = \int_\tau^\infty f_Z(z)\,\Phi\!\left(\frac{c - m(z)}{s_{S|Z}}\right)dz$   '
             r'(bell of harm scores $\times$ miss curve, past the wall)', fontsize=12)
plt.tight_layout(rect=(0, 0.08, 1, 0.97))
fig.savefig('/mnt/user-data/outputs/bell_times_miss.png', dpi=160, bbox_inches='tight')
for H0, lams in rows.items():
    for lam in lams:
        P = pieces(lam, H0); print(f'H0={H0} lam={lam}: sigma_Z={P["sZ"]:.2f} u={P["u"]:.2f} rho={P["rho"]:.3f} z*={P["zstar"]:.2f} H={P["H"]:.4f} U={P["FN"]:.4f}')
