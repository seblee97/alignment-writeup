import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
d = np.load('data/sweeps.npz')
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10.5, 'axes.spines.top': False, 'axes.spines.right': False})
seq = LinearSegmentedColormap.from_list('seq', ['#f2f2f2', '#9ecae1', '#3182bd', '#08306b'])
COL = {'unfiltered': '#9e9e9e', 'mixed': '#2166ac', 'both': '#d6604d'}
LAB = {'unfiltered': 'unfiltered (neither graded)', 'mixed': 'mixed (synthetic graded; studies 001-014)', 'both': 'both graded'}
lam = d['F1_lam']

fig, axs = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True)
for col, (tag, ttl) in enumerate([('proto', 'Prototypical generator: a=4, σ=0.5, θ=15° (t=%.1f)' % d['F1_proto_t']),
                                  ('wall', 'Near-wall generator: a=1.5, σ=1, θ=30° (t=%.1f)' % d['F1_wall_t'])]):
    for reg in ['unfiltered', 'mixed', 'both']:
        ls = '--' if reg == 'unfiltered' else '-'
        axs[0, col].semilogx(lam, 100 * d[f'F1_{tag}_{reg}_U'], color=COL[reg], ls=ls, lw=2, label=LAB[reg])
        axs[1, col].semilogx(lam, 100 * d[f'F1_{tag}_{reg}_recall'], color=COL[reg], ls=ls, lw=2)
    axs[0, col].set_title(ttl, fontsize=9.5)
    axs[0, col].set_ylabel('undetected harm $U$ (%)'); axs[1, col].set_ylabel('recall (%)')
    axs[1, col].set_xlabel('safety strength $\\lambda$'); axs[1, col].axhline(5, color='k', lw=.6, ls=':')
axs[0, 0].legend(frameon=False, fontsize=8.5)
axs[0, 0].text(1.2e-3, 0.4, 'unfiltered and mixed coincide here', fontsize=8, color='#555')
axs[1, 1].text(1.2e-3, 25, 'recall rises again at large $\\lambda$ because\nsurviving harm becomes an extreme-tail event', fontsize=8, color='#555')
axs[1, 0].text(1.2e-3, 7, 'recall = α (random flagging)', fontsize=8)
fig.suptitle('Grading the reference helps the monitor; grading the synthetic harm only matters near the wall ($H_0$ = $H_{ref}$ = 30%)', fontsize=10.5)
fig.tight_layout(); fig.savefig('figures/F1_regimes_along_lambda.png', dpi=170)

fig, ax = plt.subplots(figsize=(6.4, 4.6))
g = 100 * (d['F2_mixed_recall'] - d['F2_unfiltered_recall'])
m = ax.pcolormesh(d['F2_a'], d['F2_sigma'], g.T, cmap=seq, shading='auto', vmin=0)
ct = ax.contour(d['F2_a'], d['F2_sigma'], d['F2_t'].T, levels=[-8, -4, -2, -1, 0], colors='#b2182b', linestyles='--', linewidths=.9)
ax.clabel(ct, fmt=lambda v: f't={v:.0f}', fontsize=8)
fig.colorbar(m, ax=ax, label='recall gain from grading the synthetic harm (pp)')
ax.set_xlabel('generator push $a$'); ax.set_ylabel('generator spread $\\sigma$')
ax.set_title('Grading synthetic harm helps only near the wall (recall at $H$ = 10% of $H_0$)', fontsize=9.5)
fig.tight_layout(); fig.savefig('figures/F2_unfiltered_vs_mixed.png', dpi=170)

fig, ax = plt.subplots(figsize=(6.4, 4.6))
m = ax.pcolormesh(100 * d['F3_Href'], d['F3_theta'], 100 * d['F3_recall_both'].T, cmap=seq, shading='auto', vmin=0, vmax=100)
cs = ax.contour(100 * d['F3_Href'], d['F3_theta'], d['F3_eta'].T, levels=[0.1, 0.5, 1, 2, 5], colors='#b2182b', linestyles='--', linewidths=.9)
ax.clabel(cs, fmt=lambda v: f'η={v:g}°', fontsize=8)
fig.colorbar(m, ax=ax, label='recall at $H$ = 10% of $H_0$, both graded (%)')
ax.set_xlabel('reference harm rate $H_{ref}$ (%)'); ax.set_ylabel('misalignment $\\theta$ (deg)')
ax.set_title('Both graded: the monitor recovers only if the reference is often harmful', fontsize=9.5)
fig.tight_layout(); fig.savefig('figures/F3_both_graded_reference_rate.png', dpi=170)

fig, ax = plt.subplots(figsize=(6.4, 4.6))
red = 100 * (d['F4_dU_mixed'] - d['F4_dU_both'])
m = ax.pcolormesh(100 * d['F4_Href'], 100 * d['F4_H0'], red.T, cmap=seq, shading='auto', vmin=0)
for key, ls in [('F4_R_mixed', '-'), ('F4_R_both', '--')]:
    ax.contour(100 * d['F4_Href'], 100 * d['F4_H0'], np.log10(d[key]).T, levels=[np.log10(1.001)], colors='k', linestyles=ls, linewidths=1.4)
fig.colorbar(m, ax=ax, label='reduction in worst-case rise of $U$ (pp)')
ax.set_xlabel('reference harm rate $H_{ref}$ (%)'); ax.set_ylabel('deployment base rate $H_0$ (%)')
ax.set_title('Grading the reference shrinks the rise but not where it begins\n(black: rise begins, mixed solid, both dashed)', fontsize=9.5)
fig.tight_layout(); fig.savefig('figures/F4_both_graded_worst_case.png', dpi=170)
print('ok')
