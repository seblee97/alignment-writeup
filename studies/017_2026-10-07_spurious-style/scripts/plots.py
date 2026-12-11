import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
d = np.load('data/sweeps.npz')
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10.5, 'axes.spines.top': False, 'axes.spines.right': False})
seq = LinearSegmentedColormap.from_list('seq', ['#f2f2f2', '#9ecae1', '#3182bd', '#08306b'])
GC = {'cartoon': '#08306b', 'sharp': '#2171b5', 'realistic': '#6baed6', 'varied': '#9e9e9e'}
GL = {'cartoon': 'cartoon (k=8)', 'sharp': 'sharp (k=4, 1% rej.)', 'realistic': 'realistic (k=2.5, 10% rej.)', 'varied': 'varied (k=2, 10% rej.)'}
S = d['s']

# F1: (style, sharpness) plane, case A
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
K = d['K']
for ax, (key, lab, vmax) in zip(axs, [('S2_theta_eff', 'effective misalignment θ′ (deg)', 70),
                                      ('S2_A_recall0', 'recall before safety training (%)', 100),
                                      ('S2_A_recall_mh', 'recall at matched harm (%)', 100)]):
    Z = d[key] * (1 if 'theta' in key else 100)
    m = ax.pcolormesh(S, K, Z.T, cmap=seq if 'theta' in key else seq.reversed(), shading='auto', vmin=0 if 'theta' not in key else 15, vmax=vmax)
    plt.colorbar(m, ax=ax, label=lab)
    ct = ax.contour(S, K, d['S2_theta_eff'].T, levels=[20, 30, 45, 60], colors='#b2182b', linestyles='--', linewidths=.9)
    ax.clabel(ct, fmt=lambda v: f"θ′={v:.0f}°", fontsize=8)
    ax.set_xlabel('style strength $s=b/\\sigma$'); ax.set_ylabel('sharpness $k=a/\\sigma$')
axs[0].set_title('Style acts as extra misalignment'); axs[1].set_title('Monitor before safety training'); axs[2].set_title('Monitor after safety training')
fig.suptitle('Case A (style-free negatives): $\\cos\\theta\' = k\\cos\\theta/\\sqrt{k^2+s^2}$, so weakly sharp generators are hit hardest (θ = 15°, rejection 10%, $H_0$ = 30%)', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F1_style_plane.png', dpi=170)

# F2: style strength along generators, A vs B
fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
for g in GC:
    axs[0].plot(S, 100 * d[f'S1_{g}_A_recall0'], color=GC[g], lw=2, label=GL[g])
    axs[1].plot(S, 100 * d[f'S1_{g}_A_recall_mh'], color=GC[g], lw=2)
    axs[1].plot(S, 100 * d[f'S1_{g}_B_recall_mh'], color=GC[g], lw=2, ls='--')
    axs[2].plot(S, d[f'S1_{g}_B_lam_rel'] / d[f'S1_{g}_B_lam_rel'][0], color=GC[g], lw=2)
axs[0].set_ylabel('recall before safety training (%)'); axs[0].set_title('Case A: style-free negatives')
axs[1].set_ylabel('recall at matched harm (%)'); axs[1].set_title('Solid: case A.  Dashed: matched-source negatives (B)')
axs[2].set_ylabel('safety strength needed for $H=0.1H_0$\n(relative to no style)'); axs[2].set_title('Cost: safety training spent on style (A and B)')
for ax in axs: ax.set_xlabel('style strength $s=b/\\sigma$'); 
axs[0].set_ylim(0, 100); axs[1].set_ylim(0, 100); axs[0].legend(frameon=False, fontsize=8.5)
fig.suptitle('Style in the positives blinds the monitor unless the negatives share it; either way safety training wastes effort on style ($H_0$ = 30%, θ = 15°, α = 5%)', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F2_style_strength.png', dpi=170)

# F3: curves along lambda, realistic generator
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2)); lam = d['S4_lam']
SC = {0: '#9e9e9e', 1: '#6baed6', 2: '#08306b'}
for s in [0, 1, 2]:
    for case, ls in [('A', '-'), ('B', '--')]:
        if s == 0 and case == 'B': continue
        lab = f's={s}' + ('' if s == 0 else f', case {case}')
        axs[0].semilogx(lam, 100 * d[f'S4_{s}_{case}_U'], color=SC[s], ls=ls, lw=2, label=lab)
        axs[1].semilogx(lam, 100 * d[f'S4_{s}_{case}_recall'], color=SC[s], ls=ls, lw=2)
axs[0].set_ylabel('undetected harm $U$ (%)'); axs[1].set_ylabel('recall (%)'); axs[1].set_ylim(0, 102)
for ax in axs: ax.set_xlabel('safety strength $\\lambda$')
axs[0].legend(frameon=False, fontsize=8.5)
fig.suptitle('Realistic generator (k = 2.5, 10% rejection): style-free negatives multiply undetected harm before any safety training', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F3_lambda_curves.png', dpi=170)
