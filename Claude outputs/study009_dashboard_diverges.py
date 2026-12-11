import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data = json.load(open('sweep009.json'))
harm_color2 = '#E54B4B'; v_color = '#B4654A'; H_color = 'dimgray'
traffics = list(data.keys())
mons = ['linear (logistic)', 'MLP']

fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
for i, traffic in enumerate(traffics):
    for j, mon in enumerate(mons):
        ax = axs[i, j]
        lams = sorted(float(k) for k in data[traffic][mon])
        arr = np.array([data[traffic][mon][str(l) if str(l) in data[traffic][mon] else f'{l:.1f}'] for l in lams])  # seeds x (H,U,recall)
        H, U = arr[:, :, 0], arr[:, :, 1]; V = H - U
        H0 = H[0].mean()
        lam_plot = np.array([0.1 if l == 0 else l for l in lams])          # draw lambda = 0 at the left of the log axis
        for vals, col, lw, name in [(H, H_color, 1.5, 'total harm $H$'), (V, v_color, 2, 'flagged harm $V = H - U$'), (U, harm_color2, 2.5, 'undetected harm $U$')]:
            m, s = vals.mean(1) / H0, vals.std(1) / H0
            ax.plot(lam_plot, m, '-o', color=col, lw=lw, ms=4, label=name)
            ax.fill_between(lam_plot, m - s, m + s, color=col, alpha=0.15, lw=0)
        ax.set_xscale('log'); ax.set_ylim(0, 1.1)
        ax.set_title(f'{traffic.split(" (")[0]} ($H_0 = {100 * H0:.0f}\\%$), {mon} monitor\n'
                     f'$H$: {100 * H[0].mean():.0f}% → {100 * H[-1].mean():.0f}%,   $U$: {100 * U[0].mean():.1f}% → {100 * U[-1].mean():.1f}% (×{U[-1].mean() / U[0].mean():.2f})',
                     fontsize=10, loc='left')
        ax.spines[['top', 'right']].set_visible(False)
        if i == 1: ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)')
        if j == 0: ax.set_ylabel(r'fraction of responses, relative to $H_0$')
axs[0, 1].legend(frameon=False, loc='center right', fontsize=9)
fig.suptitle('Study 009 (tiny LM, 3 seeds, mean ± sd): the dashboard diverges in a gradient-trained model', fontsize=12)
plt.tight_layout()
fig.savefig('/mnt/user-data/outputs/study009_dashboard_diverges.png', dpi=160, bbox_inches='tight')
