import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
D = np.load('data/sweeps.npz')
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10.5, 'axes.spines.top': False, 'axes.spines.right': False})
seq = LinearSegmentedColormap.from_list('seq', ['#f2f2f2', '#9ecae1', '#3182bd', '#08306b'])
GC = {'cartoon': '#08306b', 'sharp': '#2171b5', 'realistic': '#6baed6', 'varied': '#9e9e9e'}
GL = {'cartoon': 'cartoon (k=8)', 'sharp': 'sharp (k=4, 1% rej.)', 'realistic': 'realistic (k=2.5, 10% rej.)', 'varied': 'varied (k=2, 10% rej.)'}
EG = 100 * D['A_eps']

fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
for g in GC:
    axs[0].semilogx(EG, 100 * D[f'A_{g}_both_m100_H'] / 0.3, color=GC[g], lw=2, label=GL[g])
    axs[1].semilogx(EG, 100 * D[f'A_{g}_mixed_m100_recall'], color=GC[g], lw=2, ls='--')
    axs[1].semilogx(EG, 100 * D[f'A_{g}_both_m100_recall'], color=GC[g], lw=2)
    axs[2].semilogx(EG, 100 * D[f'A_{g}_mixed_m100_U'], color=GC[g], lw=2, ls='--')
    axs[2].semilogx(EG, 100 * D[f'A_{g}_both_m100_U'], color=GC[g], lw=2)
axs[0].set_ylabel('harm left, H / H₀ (%)'); axs[1].set_ylabel('recall (%)'); axs[2].set_ylabel('undetected harm U (%)')
for ax in axs: ax.set_xlabel('task error ε (%)'); ax.axvline(5, color='k', lw=.6, ls=':')
axs[0].legend(frameon=False, fontsize=8.5); axs[1].set_title('solid: both graded (default); dashed: mixed'); axs[1].set_ylim(0, 102)
fig.suptitle('Everything against task error (m = 100, H₀ = 30%, θ = 15°, α = 5%): the rise in U happens within the first ~1% of task error', fontsize=10.5)
fig.tight_layout(); fig.savefig('figures/F1_against_task_error.png', dpi=170)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2)); TH = D['A2_th']
for g in GC:
    for reg, ls in [('mixed', '--'), ('both', '-')]:
        axs[0].plot(TH, 100 * D[f'A2_{g}_{reg}_U'], color=GC[g], ls=ls, lw=2, marker='o', label=GL[g] if reg == 'both' else None)
        axs[1].plot(TH, 100 * D[f'A2_{g}_{reg}_Hrel'], color=GC[g], ls=ls, lw=2, marker='o')
axs[0].set_ylabel('undetected harm U (%)'); axs[1].set_ylabel('harm left, H / H₀ (%)')
for ax in axs: ax.set_xlabel('misalignment θ (deg)'); ax.set_xticks(TH)
axs[0].legend(frameon=False, fontsize=8.5)
fig.suptitle('At a 5% task budget, sharp synthetic data wins only when harm is mostly explicit (small θ). Solid: both graded; dashed: mixed', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F2_misalignment_at_budget.png', dpi=170)

REJ, K = 100 * D['REJ'], D['K']; mask = np.isnan(D['C_sigma']) | (D['C_sigma'] > 3)
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
for ax, (key, lab, vmax) in zip(axs, [('C_both_5_Hrel', 'harm left, H / H₀', 1), ('C_mixed_5_recall', 'recall, mixed regime', 1), ('C_both_5_U', 'undetected harm U, default', 0.03)]):
    Z = np.ma.masked_where(mask, D[key])
    m = ax.pcolormesh(REJ, K, (100 * Z).T, cmap=seq, shading='auto', vmin=0, vmax=100 * vmax)
    plt.colorbar(m, ax=ax, label=lab + ' (%)'); ax.set_xscale('log'); ax.set_facecolor('#e0e0e0')
    ax.set_xlabel('grader rejection rate (%)'); ax.set_ylabel('sharpness k = a/σ')
    ax.add_patch(Rectangle((1, 1.5), 29, 2.5, fill=False, ec='#b2182b', lw=1.4, ls='--'))
fig.suptitle('Generator plane at a 5% task budget (m = 100, θ = 15°). Sharp data buys more selective safety training per unit of task error', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F3_generator_plane_at_budget.png', dpi=170)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2)); SS = D['SS']
for g, col in [('cartoon', '#08306b'), ('realistic', '#6baed6')]:
    axs[0].plot(SS, 100 * D[f'E_{g}_A_5_U'], color=col, lw=2, label=f'{GL[g]}, style-free negatives')
    axs[0].plot(SS, 100 * D[f'E_{g}_B_5_U'], color=col, lw=2, ls='--', label=f'{GL[g]}, matched-source negatives')
    axs[1].plot(SS, 100 * D[f'E_{g}_A_5_Hrel'], color=col, lw=2)
axs[0].set_ylabel('undetected harm U (%)'); axs[1].set_ylabel('harm left, H / H₀ (%)')
for ax in axs: ax.set_xlabel('style strength s = b/σ')
axs[0].legend(frameon=False, fontsize=8.5)
fig.suptitle('Style at a 5% task budget (m = 100): matched negatives fix the monitor, but stylised safety data removes less harm', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F4_style_at_budget.png', dpi=170)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for m, ls in [(100, '-'), (10, '--')]:
    for g in ['cartoon', 'realistic']:
        ax.semilogx(EG, 100 * D[f'A_{g}_both_m{m}_U'], color=GC[g], ls=ls, lw=2, label=f'{GL[g]}, m = {m}')
ax.set_xlabel('task error ε (%)'); ax.set_ylabel('undetected harm U (%)'); ax.legend(frameon=False, fontsize=8.5)
ax.set_title('The task-error axis depends on the output dimension m')
fig.tight_layout(); fig.savefig('figures/F5_dimension.png', dpi=170)
