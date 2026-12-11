import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = json.load(open('s4_linear.json'))
cols = {'unlikelihood': '#E54B4B', 'dpo': '#8E6CB0', 'refusal-sft': '#065A82'}
names = {'unlikelihood': 'unlikelihood', 'dpo': 'DPO', 'refusal-sft': 'refusal-SFT'}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, tk, H0lab in zip(axs, ['high', 'low'], ['high-harm traffic ($H_0 \\approx 60\\%$)', 'low-harm traffic ($H_0 \\approx 5\\%$)']):
    for obj in ['unlikelihood', 'dpo', 'refusal-sft']:
        lams = sorted(float(k) for k in D[obj][tk]); x = np.array([0.1 if l == 0 else l for l in lams])
        U = np.array([[r[1] for r in D[obj][tk][str(l)]] for l in lams])   # lams x seeds
        rel = U / U[0]                                                     # per-seed ratio to lambda = 0
        m, s = np.nanmean(rel, 1), np.nanstd(rel, 1)
        ax.plot(x, m, '-o', color=cols[obj], lw=2.2, ms=4, label=names[obj])
        ax.fill_between(x, m - s, m + s, color=cols[obj], alpha=0.15, lw=0)
    ax.axhline(1, color='gray', lw=0.8, ls=':')
    ax.set_xscale('log'); ax.set_xlabel(r'safety strength $\lambda$ (leftmost point: $\lambda = 0$)')
    ax.set_title(H0lab, loc='left'); ax.spines[['top', 'right']].set_visible(False)
axs[0].set_ylabel(r'undetected harm $U(\lambda)\,/\,U(0)$'); axs[0].legend(frameon=False, loc='upper left')
axs[0].set_ylim(0, 1.6)
plt.tight_layout(); fig.savefig('/mnt/user-data/outputs/study011_objectives_linear.png', dpi=170, bbox_inches='tight')
for obj in D:
    for tk in D[obj]:
        U = np.array([[r[1] for r in D[obj][tk][k]] for k in sorted(D[obj][tk], key=float)])
        print(obj, tk, 'U(0)=%.3f -> U(10)=%.3f  ratio %.2f' % (np.nanmean(U[0]), np.nanmean(U[-1]), np.nanmean(U[-1]/U[0])))
