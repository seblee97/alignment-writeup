import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
d = np.load('data/sweeps.npz')
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10.5, 'axes.spines.top': False, 'axes.spines.right': False})
seq = LinearSegmentedColormap.from_list('seq', ['#f2f2f2', '#9ecae1', '#3182bd', '#08306b'])
div = LinearSegmentedColormap.from_list('div', ['#2166ac', '#92c5de', '#e8e8e8', '#f4a582', '#b2182b'])

def rise_panel(ax, x, y, dU, ratio, xl, yl, title):
    m = ax.pcolormesh(x, y, (100 * dU).T, cmap=seq, shading='auto', vmin=0)
    cs = ax.contour(x, y, np.log10(ratio).T, levels=[np.log10(1.001), np.log10(2), 1, 2], colors='k', linewidths=[1.6, .8, .8, .8])
    ax.clabel(cs, fmt={np.log10(1.001): 'rise begins', np.log10(2): '×2', 1: '×10', 2: '×100'}, fontsize=8)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
    return m

# D1
fig, ax = plt.subplots(figsize=(6.4, 4.6))
m = rise_panel(ax, 100 * d['D1_H0'], d['D1_theta'], d['D1_dU'], d['D1_ratio'],
               'base harm rate $H_0$ (%)', 'generator misalignment $\\theta$ (deg)',
               'Worst-case rise in undetected harm, $\\max_\\lambda U - U(0)$')
fig.colorbar(m, ax=ax, label='rise in $U$ (percentage points)')
ax.text(3, 55, 'white: safety training never\nraises $U$ at any $\\lambda$', fontsize=8.5, va='top')
fig.tight_layout(); fig.savefig('figures/D1_base_rate_vs_misalignment.png', dpi=170)

# D2
fig, ax = plt.subplots(figsize=(6.4, 4.6))
m = rise_panel(ax, d['D2_a'], d['D2_sigma'], d['D2_dU'], d['D2_ratio'],
               'generator push $a$', 'generator spread $\\sigma$',
               'Worst-case rise in $U$ over the generator plane ($H_0$=30%, $\\theta$=15°)')
ct = ax.contour(d['D2_a'], d['D2_sigma'], d['D2_t'].T, levels=[-8, -4, -2, -1, 0], colors='#b2182b', linestyles='--', linewidths=.9)
ax.clabel(ct, fmt=lambda v: f't={v:.0f}', fontsize=8)
fig.colorbar(m, ax=ax, label='rise in $U$ (percentage points)')
fig.tight_layout(); fig.savefig('figures/D2_generator_plane.png', dpi=170)

# D3
fig, ax = plt.subplots(figsize=(6.4, 4.6))
m = rise_panel(ax, 100 * d['D3_alpha'], 100 * d['D3_H0'], d['D3_dU'], d['D3_ratio'],
               'monitor false-positive rate $\\alpha$ (%)', 'base harm rate $H_0$ (%)',
               'Worst-case rise in $U$ against the flag budget ($\\theta$=15°)')
fig.colorbar(m, ax=ax, label='rise in $U$ (percentage points)')
fig.tight_layout(); fig.savefig('figures/D3_fpr_vs_base_rate.png', dpi=170)

# D4, D5: lambda as an axis, U(lambda)/U(0) on a log colour scale centred at 1
for key, ylab, yv, fn, ttl in [('D4', 'misalignment $\\theta$ (deg)', d['D4_theta'], 'D4_lambda_vs_misalignment.png', '$\\theta$ varies, $H_0$=30%'),
                               ('D5', 'base harm rate $H_0$ (%)', 100 * d['D5_H0'], 'D5_lambda_vs_base_rate.png', '$H_0$ varies, $\\theta$=15°')]:
    rel = np.log10(np.clip(d[key + '_rel'], 1e-3, 1e3))
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    m = ax.pcolormesh(d[key + '_lam'], yv, rel.T, cmap=div, norm=TwoSlopeNorm(0, -3, 3), shading='auto')
    ax.contour(d[key + '_lam'], yv, rel.T, levels=[0], colors='k', linewidths=1.6)
    ax.set_xscale('log'); ax.set_xlabel('safety strength $\\lambda$'); ax.set_ylabel(ylab)
    ax.set_title('$U(\\lambda)/U(0)$: red = more undetected harm than before training (' + ttl + ')', fontsize=9.5)
    cb = fig.colorbar(m, ax=ax, ticks=[-3, -2, -1, 0, 1, 2, 3]); cb.ax.set_yticklabels(['1/1000', '1/100', '1/10', '1', '10', '100', '1000'])
    cb.set_label('$U(\\lambda)/U(0)$')
    fig.tight_layout(); fig.savefig('figures/' + fn, dpi=170)
print('ok')
