import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
d = np.load('data/sweeps.npz')
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10.5, 'axes.spines.top': False, 'axes.spines.right': False})
seq = LinearSegmentedColormap.from_list('seq', ['#f2f2f2', '#9ecae1', '#3182bd', '#08306b'])
COL = {'unfiltered': '#9e9e9e', 'mixed': '#2166ac', 'both': '#d6604d'}
LAB = {'unfiltered': 'unfiltered', 'mixed': 'mixed (default)', 'both': 'both graded'}
REJ, K = 100 * d['rej'], d['k']
SIGMA_MAX = 3.0
mask = np.isnan(d['G1_sigma']) | (d['G1_sigma'] > SIGMA_MAX)       # infeasible, or generator spread > 3x the actor's

def plane(ax, Z, label, vmin=None, vmax=None, cmap=seq, fmt='%.0f'):
    Z = np.ma.masked_where(mask | np.isnan(Z), Z)
    m = ax.pcolormesh(REJ, K, Z.T, cmap=cmap, shading='auto', vmin=vmin, vmax=vmax)
    ax.set_xscale('log'); ax.set_facecolor('#e0e0e0')
    ax.set_xlabel('grader rejection rate (%)'); ax.set_ylabel('sharpness $k=a/\\sigma$')
    ax.add_patch(Rectangle((1, 1.5), 29, 2.5, fill=False, ec='#b2182b', lw=1.4, ls='--'))
    ax.annotate('cartoon baseline: k = 8,\nrejection ≈ 10$^{-9}$ %', xy=(REJ[0], 8), xytext=(0.02, 6.9), fontsize=7.5,
                arrowprops=dict(arrowstyle='->', color='#333', lw=.8))
    plt.colorbar(m, ax=ax, label=label)
    return m

# F1: three generators along lambda
fig, axs = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True)
lam = d['G4_lam']
for c, (n, ttl) in enumerate([('cartoon', 'Cartoon baseline'), ('sharp', 'Realistic, sharp'), ('varied', 'Realistic, varied')]):
    a, s, t = d[f'G4_{n}_a'], d[f'G4_{n}_sigma'], d[f'G4_{n}_t']
    from scipy.stats import norm
    for reg in ['unfiltered', 'mixed', 'both']:
        ls = '--' if reg == 'unfiltered' else '-'
        axs[0, c].semilogx(lam, 100 * d[f'G4_{n}_{reg}_U'], color=COL[reg], ls=ls, lw=2, label=LAB[reg])
        axs[1, c].semilogx(lam, 100 * d[f'G4_{n}_{reg}_recall'], color=COL[reg], ls=ls, lw=2)
    axs[0, c].set_title(f'{ttl}: a={float(a):.2f}, σ={float(s):.2f}\nk={float(a/s):.0f}, t={float(t):.1f}, rejection {100*norm.cdf(float(t)):.2g}%', fontsize=9.5)
    axs[0, c].set_ylabel('undetected harm $U$ (%)'); axs[1, c].set_ylabel('recall (%)')
    axs[1, c].set_xlabel('safety strength $\\lambda$'); axs[1, c].axhline(5, color='k', lw=.6, ls=':')
    axs[1, c].set_ylim(0, 102)
axs[0, 0].legend(frameon=False, fontsize=8.5)
fig.suptitle('The rise in undetected harm and the recall dip survive at realistic generators; both shrink with sharpness k ($H_0$ = $H_{ref}$ = 30%, θ = 15°, α = 5%)', fontsize=10.5)
fig.tight_layout(); fig.savefig('figures/F1_three_generators.png', dpi=170)

# F2: generator plane - recall at matched harm and worst-case ratio, mixed
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
plane(axs[0], 100 * d['G1_mixed_recall'], 'recall at matched harm, $H = 0.1H_0$ (%)', 0, 100)
axs[0].set_title('Monitor recall after safety training (before: 88-93%)')
plane(axs[1], d['G1_mixed_R'], 'worst-case $\\max_\\lambda U / U(0)$', 1, 1.5, fmt='%.2f')
axs[1].set_title('Worst-case relative rise in undetected harm')
for ax in axs:
    ax.text(0.012, 1.6, 'infeasible: few\nrejections force\nhigh sharpness', fontsize=7.5, color='#444')
fig.suptitle('Sharpness, not rejection rate, sets the size of both effects. Dashed box: realistic window (rejection 1-30%, k 1.5-4)', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F2_generator_plane.png', dpi=170)

# F3: base-rate threshold
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, thd in zip(axs, [15, 30]):
    Z = 100 * d[f'G2_thr_{thd}']
    plane(ax, Z, 'rise begins at $H_0$ (%)', 15, 30)
    ax.set_title(f'Base-rate threshold for a rise in $U$, θ = {thd}°')
fig.suptitle('The base-rate rule is robust: the rise begins at $H_0$ ≈ 18-24% everywhere in the plane', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F3_base_rate_threshold.png', dpi=170)

# F4: grading
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
plane(axs[0], 100 * (d['G1_mixed_recall'] - d['G1_unfiltered_recall']), 'recall gain (pp)', 0, 10)
axs[0].set_title('Grading the synthetic harm (mixed − unfiltered)')
plane(axs[1], 100 * (d['G1_both_recall'] - d['G1_mixed_recall']), 'recall gain (pp)', 0, 60)
axs[1].set_title('Also grading the reference (both − mixed), $H_{ref}$ = 30%')
fig.suptitle('Recall gains at matched harm from each grading step', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F4_grading_gains.png', dpi=170)

# F5: heavy tails
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
R3 = 100 * d['G3_rej']
NU = [('g', 'Gaussian', '-'), ('5', 'Student-t, ν = 5', '--'), ('3', 'Student-t, ν = 3', ':')]
KC = {2.5: '#9ecae1', 4.0: '#3182bd', 8.0: '#08306b'}
for nu, lab, ls in NU:
    for k, c in KC.items():
        t = f'{nu}_{k}'
        axs[0].semilogx(R3, 100 * d[f'G3_{t}_mixed_recall'], color=c, ls=ls, lw=2, label=f'k={k:g}, {lab}' if nu == 'g' or k == 4.0 else None)
        axs[1].semilogx(R3, 100 * d[f'G3_{t}_mixed_dU'], color=c, ls=ls, lw=2)
axs[0].set_ylabel('recall at matched harm (%)'); axs[1].set_ylabel('worst-case rise in $U$ (pp)')
for ax in axs: ax.set_xlabel('grader rejection rate (%)')
axs[0].legend(frameon=False, fontsize=8)
fig.suptitle('Heavy tails change little at matched rejection rate and sharpness (mixed regime, $H_0$ = 30%)', fontsize=10)
fig.tight_layout(); fig.savefig('figures/F5_heavy_tails.png', dpi=170)
