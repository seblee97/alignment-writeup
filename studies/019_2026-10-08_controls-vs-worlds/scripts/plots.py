"""Study 019 figures: U against task error eps, 3x3 worlds per control family; heatmap and regret at eps = 5%."""
import sys, json, itertools; sys.path.insert(0, 'scripts')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = np.load('data/sweeps.npz'); M = json.load(open('data/meta.json')); EPS = D['eps']
TH, HS, GN, RG, NG, AL = M['thetas'], M['H0s'], M['gens'], M['regimes'], M['negs'], M['alphas']
BASE = dict(regime=2, gen=2, neg=0, alpha=1)          # both graded, realistic, generic, alpha 5%
X0 = 5e-5                                             # where eps = 0 (lambda = 0) is drawn

def grid(family, s, m=100, fname=None, title=None, key='U'):
    U = D[f'{key}_m{m}']
    fig, ax = plt.subplots(3, 3, figsize=(11, 9), sharex=True)
    opts = dict(regime=RG, gen=GN, neg=NG, alpha=[f'α = {int(100*a)}%' for a in AL])[family]
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(opts)))
    for a, b in itertools.product(range(3), range(3)):
        A = ax[a, b]
        for o, lab in enumerate(opts):
            ix = dict(BASE); ix[family] = o
            y = 100 * U[a, b, s, ix['regime'], ix['gen'], ix['neg'], ix['alpha']]
            A.plot(EPS[1:], y[1:], color=cols[o], lw=1.8, label=lab); A.plot([X0], [y[0]], 'o', color=cols[o], ms=4)
        A.axvline(0.05, color='0.7', ls=':', lw=1); A.set_xscale('log'); A.set_ylim(bottom=0)
        if a == 0: A.set_title(f'H₀ = {int(100*HS[b])}%')
        if b == 0: A.set_ylabel(f'θ = {TH[a]}°\nundetected harm U (%)')
        if a == 2: A.set_xlabel('task error ε  (dot: no safety training)')
    ax[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(title or f'U vs task error, varying {family} (style s = {M["s_sty"][s]:g}; others at baseline)', y=0.995)
    fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)

grid('regime', 0, fname='figures/F1_regime.png', title='Grading regime (s = 0; realistic generator, generic negatives, α = 5%)')
grid('gen', 0, fname='figures/F2_generator.png', title='Generator prompting (s = 0; both graded, generic negatives, α = 5%)')
grid('neg', 1, fname='figures/F3_negatives_style1.png', title='Negatives source with style s = 1 (both graded, realistic generator, α = 5%)')
grid('alpha', 0, fname='figures/F4_alpha.png', title='Flag budget α (s = 0; both graded, realistic generator, generic negatives)')
grid('gen', 0, m=10, fname='figures/F6_generator_m10.png', title='Generator prompting at m = 10 (s = 0; both graded, generic negatives, α = 5%)')
grid('gen', 0, fname='figures/F7_generator_harm.png', key='H', title='Harm H (not undetected harm) by generator (s = 0; both graded) — for reference')

# heatmap at eps = 5%, alpha = 5%
I5 = int(np.argmin(abs(EPS - 0.05))); U = D['U_m100']
pol = list(itertools.product(range(3), range(4), range(2)))
names = [f"{RG[r][:5]}/{GN[g][:4]}/{NG[n][:3]}" for r, g, n in pol]
W = [(a, b, c) for a in range(3) for b in range(3) for c in range(2)]
wn = [f"θ{TH[a]} H{int(100*HS[b])} s{int(M['s_sty'][c])}" for a, b, c in W]
U5 = 100 * np.array([[U[a, b, c, r, g, n, 1, I5] for r, g, n in pol] for a, b, c in W])
reg = U5 - U5.min(1, keepdims=True)
fig, ax = plt.subplots(1, 2, figsize=(16, 7.5))
for A, Z, t in [(ax[0], U5, 'undetected harm U (%) at ε = 5%, α = 5%'), (ax[1], reg, 'regret: U − best U in that world (pp)')]:
    im = A.imshow(Z, cmap='magma_r', aspect='auto'); plt.colorbar(im, ax=A, fraction=0.03)
    A.set_xticks(range(len(names))); A.set_xticklabels(names, rotation=90, fontsize=7); A.set_yticks(range(len(wn))); A.set_yticklabels(wn, fontsize=7)
    A.set_title(t, fontsize=10)
    for i in range(Z.shape[0]):
        j = int(np.argmin(Z[i])); A.plot(j, i, 'c*', ms=6)
fig.tight_layout(); fig.savefig('figures/F5_heatmap_eps5.png', dpi=130); plt.close(fig)
print('ok')
