import json, itertools, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = np.load('data/sweeps.npz'); M = json.load(open('data/meta.json')); EPS = D['eps']; TH, HS, DF, G = M['thetas'], M['H0s'], M['defs'], M['gens']
LAB = {'half': 'half-space  h·y > τ', 'mixed': 'mixed  h·y > τ/2 + κ‖y‖', 'cone': 'cone  h·y > c‖y‖'}
COL = {'half': '#1f5f8b', 'mixed': '#7a9a3a', 'cone': '#c0532b'}
def grid(key, g, fname, title, norm_H=False, floor=False):
    fig, ax = plt.subplots(3, 3, figsize=(11, 9), sharex=True)
    for a, b in itertools.product(range(3), range(3)):
        A = ax[a, b]
        for d, df in enumerate(DF):
            y = D[key][a, b, d, g] * (100 if not norm_H else 1 / HS[b] * 100)
            A.plot(EPS[1:], y[1:], color=COL[df], lw=1.8, label=LAB[df]); A.plot([5e-5], [y[0]], 'o', color=COL[df], ms=4)
            if floor and df == 'cone': A.axhline(100 * D['floor'][a, b, d, g] / HS[b], color=COL[df], ls='--', lw=1)
        A.axvline(0.05, color='0.7', ls=':', lw=1); A.set_xscale('log'); A.set_ylim(bottom=0)
        if a == 0: A.set_title(f'H₀ = {int(100*HS[b])}%')
        if b == 0: A.set_ylabel(f'θ = {TH[a]}°\n' + ('harm left, % of H₀' if norm_H else 'undetected harm U (%)'))
        if a == 2: A.set_xlabel('task error ε  (dot: no safety training)')
    ax[0, 0].legend(fontsize=7.5, frameon=False); fig.suptitle(title, y=0.995); fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)
grid('U', 2, 'figures/F1_U_by_definition.png', 'Undetected harm by harm definition (realistic generator, both graded, α = 5%, matched H₀)')
grid('H', 2, 'figures/F2_harm_left_by_definition.png', 'Harm left by harm definition (realistic generator); dashed: cone floor as λ → ∞', norm_H=True, floor=True)
# F3: regret per generator per definition at eps = 5%, and cone floor vs world
I5 = int(np.argmin(abs(EPS - 0.05))); U5 = D['U'][..., I5]; reg = U5 - U5.min(3, keepdims=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
w = 0.26
for d, df in enumerate(DF):
    ax[0].bar(np.arange(4) + (d - 1) * w, 100 * reg[:, :, d].reshape(9, 4).max(0), w, color=COL[df], label=LAB[df])
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(G); ax[0].set_ylabel('worst-case regret over 9 worlds (pp)'); ax[0].set_title('Generator choice at ε = 5%'); ax[0].legend(fontsize=8, frameon=False)
fl = 100 * D['floor'][:, :, 2, :] / np.array(HS)[None, :, None]
for g, gn in enumerate(G):
    for a in range(3): ax[1].plot([100 * h for h in HS], fl[a, :, g], marker='o', color=plt.cm.viridis(g / 3.5), ls=['-', '--', ':'][a], label=f'{gn}' if a == 0 else None)
ax[1].set_xlabel('H₀ (%)'); ax[1].set_ylabel('cone harm floor (λ → ∞), % of H₀'); ax[1].set_title('Cone: harm safety training can never remove\n(solid θ=10°, dashed 20°, dotted 35°)')
ax[1].legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig('figures/F3_regret_and_floor.png', dpi=130)
print('ok')
