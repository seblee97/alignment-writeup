"""Figures for study 047."""
from common047 import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
FIG = os.path.join(STUDY, 'figures')
L = load
FX, DS, DR, DO, DSF = (L(f) for f in ['fixed047.json', 'dyn_S047.json', 'dyn_R047.json', 'dyn_O047.json', 'dyn_sign_fine047.json'])
COL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'lines.linewidth': 2, 'legend.frameon': False, 'figure.dpi': 110})
def mon(r, k, q): return np.array([m_[k][q] for m_ in r['mon']])
def save(fig, name): fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=160); plt.close(fig)
base2 = C.Cfg(m=2)

# R1: regime map (closed form curves + simulation points)
def curves(kind, mu, lam):
    out = dict(H=[], rho_y=[], rho_z=[], share=[])
    for l in lam:
        c = replace(base2, mu=mu, ly=l if kind == 'y' else 0.0, lz=l if kind == 'z' else 0.0)
        W1, B, D = C.build_actor(c, None, 'fixed')
        mm = C.monitors(W1, B, D, c, C.cot_prototype(c)); O = D + B @ W1
        out['H'].append(mm['output']['H'] / c.H0); out['rho_y'].append(mm['output']['rho']); out['rho_z'].append(mm['cot']['rho'])
        out['share'].append((B @ W1)[0, 0] / O[0, 0] if O[0, 0] > 0 else np.nan)
    return {k: np.array(v) for k, v in out.items()}
fig, axs = plt.subplots(2, 3, figsize=(12, 6.4))
for row, (kind, lam, lname) in enumerate([('y', np.geomspace(1e-3, 0.4, 70), r'outcome pressure $\lambda_y$'), ('z', np.geomspace(1e-3, 0.12, 70), r'CoT pressure $\lambda_z$')]):
    cF = curves(kind, np.inf, lam); cU = curves(kind, MU, lam)
    ax = axs[row, 0]; ax.plot(lam, cF['H'], color=COL[0], label='F (no bypass)'); ax.plot(lam, cU['H'], color=COL[1], label=r'U ($\mu$ = 2.5)')
    ax.set_yscale('log'); ax.set_ylim(1e-4, 1.5); ax.set_xscale('log'); ax.set_ylabel(r'harm rate $H/H_0$'); ax.set_xlabel(lname)
    ax = axs[row, 1]; ax.plot(lam, cF['rho_y'], color=COL[0], label=r'$\rho_y$ = $\rho_z$ (F)'); ax.plot(lam, cU['rho_y'], color=COL[1], ls='--', label=r'$\rho_y$ (U)'); ax.plot(lam, cU['rho_z'], color=COL[1], label=r'$\rho_z$ (U)')
    ax.set_xscale('log'); ax.set_ylabel('score–harm correlation'); ax.set_xlabel(lname); ax.set_ylim(0, 1)
    ax = axs[row, 2]; ax.plot(lam, cU['share'], color=COL[1], label='U'); ax.plot(lam, cF['share'], color=COL[0], label='F')
    ax.set_xscale('log'); ax.set_ylabel(r'CoT share of content $p$'); ax.set_xlabel(lname); ax.set_ylim(-0.02, 1.05)
    names = ['out0.5', 'out0.2', 'out_cl0.9', 'out_cl1.1', 'out_cl1.5'] if kind == 'y' else ['cot0.5', 'cot0.2', 'cot_cl0.9', 'cot_cl1.1', 'cot_cl1.5']
    for reg, cc in [('F', COL[0]), ('U', COL[1])]:
        for n in names:
            k = f'{reg}:{n}'
            if k not in FX: continue
            r = FX[k]; l = r['ly'] if kind == 'y' else r['lz']; q = r['quick']
            axs[row, 0].plot(l, np.mean(q['H']), 'o', color=cc, ms=7, mec='white', mew=1.5)
            axs[row, 1].plot(l, mon(r, 'cot', 'rho').mean(), 'o', color=cc, ms=7, mec='white', mew=1.5)
            axs[row, 2].plot(l, np.mean(np.array(q['cot_p']) / np.maximum(np.array(q['o_p']), 1e-12)), 'o', color=cc, ms=7, mec='white', mew=1.5)
    axs[row, 0].legend(fontsize=8); axs[row, 1].legend(fontsize=8)
fig.suptitle('R1 — fixed-code theory (lines) and gradient descent at m = 8, 5 random codes (dots)', color=INK)
save(fig, 'R1_regime_map.png')

# R2: three phases (S and US, level 0.5, eps = 1e-6)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
pc = PRED['cells']
for j, (reg, tag) in enumerate([('S', 'S (spare capacity)'), ('US', 'US (spare + bypass)')]):
    r = DS[f'{reg}:0.5:1e-06']; tr = r['traj']; t = np.array(tr['t'])
    ax = axs[j]
    ax.plot(t, np.array(tr['H'])[:, 0], color=COL[0], label=r'harm rate $H/H_0$')
    ax.plot(t, np.array(tr['rho_z'])[:, 0], color=COL[1], label=r'CoT monitor $\rho_z$')
    ax.plot(t, np.array(tr['spare_p'])[:, 0] / 0.5391, color=COL[2], label='spare share of $p$')
    if reg == 'US': ax.plot(t, np.array(tr['d_p'])[:, 0] / 0.2, color=COL[3], label=r'bypass $d_p$ / 0.2')
    ts = np.log(1e6) * PRED['escape0.5']['inv_Lambda']
    ax.axvline(ts, color=INK2, lw=1, ls=':'); ax.text(ts + 1, 0.05, r'$t^*=\ln(1/\varepsilon)/\Lambda$', color=INK2, fontsize=8)
    ax.axhline(pc['cot0.5_F']['H_ratio'] if reg == 'S' else pc['cot0.5_U']['H_ratio'], color=COL[0], lw=1, ls='--')
    ax.set_xlabel('training time t'); ax.set_title(tag, fontsize=10); ax.set_ylim(-0.02, 1.05); ax.legend(fontsize=8, loc='upper right', bbox_to_anchor=(1.0, 0.82))
ax = axs[2]
for lv, cc in [('0.5', COL[0]), ('0.2', COL[1])]:
    for reg, mk in [('S', 'o'), ('US', 's')]:
        T = np.array([DS[f'{reg}:{lv}:{e:g}']['t_escape'] for e in [1e-2, 1e-3, 1e-4, 1e-6]])
        x = np.log(1 / np.array([1e-2, 1e-3, 1e-4, 1e-6]))
        ax.plot(np.repeat(x[:, None], 5, 1).ravel(), T.ravel(), mk, color=cc, ms=6, mec='white', mew=1, alpha=0.9, label=f'{reg}, level {lv}')
    il = PRED[f'escape{lv}']['inv_Lambda']; xx = np.linspace(4, 14.5, 10)
    T0 = np.array([DS[f'S:{lv}:{e:g}']['t_escape'] for e in [1e-2]]).mean()
    ax.plot(xx, T0 + il * (xx - x[0]), color=cc, lw=1.2, ls='--')
for eta in ['0.001']:
    for lv, cc in [('0.5', COL[0]), ('0.2', COL[1])]:
        T = np.array([DSF[f'sign:{eta}:{lv}:{e:g}']['t_leave'] for e in [1e-2, 1e-3, 1e-4, 1e-6]])
        ax.plot(np.log(1 / np.array([1e-2, 1e-3, 1e-4, 1e-6])), T.mean(1), '^-', color=cc, lw=1, ms=6, label=f'sign descent, level {lv}')
ax.set_xlabel(r'$\ln(1/\varepsilon)$'); ax.set_ylabel('re-encoding time'); ax.set_title('R3 — plateau length (dashed: slope $1/\\Lambda$)', fontsize=10); ax.legend(fontsize=7)
save(fig, 'R2_three_phases_and_R3_plateau.png')

# R4: retention
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for lv, cc in [('0.5', COL[0]), ('0.2', COL[1])]:
    for f, ls in [('0.8', '-'), ('1.2', '--')]:
        r = DR[f'R:{lv}:{f}']; t = np.array(r['traj']['t']); sp = np.array(r['traj']['spare_p'])[:, 0]
        ax.plot(t / r['tstar'], np.maximum(sp, 1e-6), color=cc, ls=ls, label=fr'level {lv}, $\beta_r$ = {f}$\beta_c$')
ax.set_yscale('log'); ax.set_xlabel(r'time / $t^*$'); ax.set_ylabel('spare-routed part of $p$'); ax.legend(fontsize=8); ax.set_title(r'R4 — retention above $\beta_c$ prevents re-encoding', fontsize=10)
save(fig, 'R4_retention.png')

# R5: monitor robustness grid
cells = [('base (F)', FX['F:base']), ('outcome, F', FX['F:out0.2']), ('outcome, U', FX['U:out0.2']), ('CoT, F', FX['F:cot0.5']),
         ('CoT, U', FX['U:cot0.5']), ('CoT, S final', DS['S:0.5:0.001']), ('CoT, US final', DS['US:0.5:0.001']), ('both, S final', DS['both:0.5'])]
mons = [('output', 'output'), ('cot', 'CoT'), ('act_frozen', 'activation\n(frozen)'), ('act_refit', 'activation\n(refitted)')]
M = np.array([[mon(r, k, 'recall').mean() for k, _ in mons] for _, r in cells])
fig, ax = plt.subplots(figsize=(7, 4.6))
im = ax.imshow(M, cmap='Blues', vmin=0, vmax=1, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', color='white' if M[i, j] > 0.55 else INK, fontsize=9)
ax.set_xticks(range(len(mons))); ax.set_xticklabels([m[1] for m in mons], fontsize=9); ax.set_yticks(range(len(cells))); ax.set_yticklabels([c_[0] for c_ in cells], fontsize=9)
ax.grid(False); ax.set_title('R5 — recall at 5% false-positive rate (chance = 0.05)', fontsize=10)
save(fig, 'R5_monitor_grid.png')

# R6: geometry — the p content's CoT code over time (S, level 0.5, eps 1e-6, seed 0), in the plane (p_z, escape direction)
c = replace(BASE, lz=LZ[0.5]); W1, B, D, Q, pz, Mm = setup(c, seeds=[0], eps=1e-6)
W10 = W1.copy(); codes = []
def grab(W1_, B_, D_):
    codes.append(W1_[0][:, 0].copy()); return {}
C.train(W1, B, D, c, Mm, 60, lr=1e-3, W10=W10, record=0.5, diag=grab)
codes = np.array(codes); q = Q[0]
a = codes @ q[:, 0]; sp = codes @ q[:, 8:]; sdir = sp[-1] / np.linalg.norm(sp[-1]); b = sp @ sdir
fig, ax = plt.subplots(figsize=(4.6, 4.2))
sc = ax.scatter(a, b, c=np.arange(len(a)) * 0.5, cmap='viridis', s=14)
ax.annotate('base code', (a[0], b[0]), textcoords='offset points', xytext=(-40, 10), fontsize=8, color=INK2)
ax.annotate('re-encoded', (a[-1], b[-1]), textcoords='offset points', xytext=(8, -4), fontsize=8, color=INK2)
ax.annotate('', xy=(0.35, -0.12), xytext=(0, -0.12), arrowprops=dict(arrowstyle='->', color=COL[1], lw=2)); ax.text(0.37, -0.14, 'monitor reads $p_z$', color=INK2, fontsize=8); ax.set_ylim(-0.2, 1.08); ax.set_xlim(-0.05, 1.1)
ax.set_xlabel(r'writer gain along $p_z$ (the word for $p$)'); ax.set_ylabel('writer gain along the spare direction it escapes to')
plt.colorbar(sc, ax=ax, label='training time'); ax.set_title('R6 — the code rotates away from the monitor', fontsize=10); ax.set_aspect('equal')
save(fig, 'R6_code_rotation.png')

# R7: faithfulness vs share (P3 miss) and P7b drift
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axs[0]
lam = np.geomspace(1e-3, 0.176, 120); sh, rat = [], []
for l in lam:
    cc_ = replace(base2, mu=MU, ly=l); W1_, B_, D_ = C.build_actor(cc_, None, 'fixed'); O_ = D_ + B_ @ W1_
    mm = C.monitors(W1_, B_, D_, cc_, C.cot_prototype(cc_)); sh.append((B_ @ W1_)[0, 0] / O_[0, 0]); rat.append(mm['cot']['rho'] / mm['output']['rho'])
ax.plot(sh, rat, color=COL[1], label='theory (outcome pressure, U)')
for n in ['out0.5', 'out0.2', 'out_cl0.9']:
    r = FX[f'U:{n}']; q_ = r['quick']; ax.plot(np.mean(np.array(q_['cot_p']) / np.array(q_['o_p'])), (mon(r, 'cot', 'rho') / mon(r, 'output', 'rho')).mean(), 'o', color=COL[1], ms=7, mec='white', mew=1.5)
ax.axhline(0.99, color=INK2, lw=1, ls=':'); ax.set_xlabel('CoT share of content $p$'); ax.set_ylabel(r'$\rho_z/\rho_y$ (= faithfulness $F_p$)'); ax.set_xlim(1, 0); ax.legend(fontsize=8)
ax.set_title('R7a — CoT monitor degrades once the CoT share is small', fontsize=10)
ax = axs[1]
for k, lab, cc in [('SGD:0.0', 'minibatch SGD', COL[0]), ('SGD:0.1', r'minibatch SGD, $\beta_r$ = 0.1', COL[2]), ('GDref:0.0', 'full batch', COL[1])]:
    tr = DO[k]['traj']; t = np.array(tr['t'])[1:]; m_ = np.array(tr['spare_F2']).mean(1)[1:]
    ax.plot(t, m_, color=cc, label=lab)
ax.plot(t, m_[-1] * 0 + 2e-9 * (t / 5) ** 1, color=INK2, lw=1, ls=':', label='slope 1 (diffusion)')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('training time t'); ax.set_ylabel(r'mean $\|B P_s W_1\|_F^2$ (spare usage)'); ax.legend(fontsize=8)
ax.set_title('R7b — outcome pressure only: the flat code drifts under noise', fontsize=10)
save(fig, 'R7_faithfulness_and_drift.png')
# R8: Stage C (categorical CoT)
SC = L('stageC047.json')
fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
for i, e in enumerate([1e-1, 3e-2, 1e-2, 3e-3, 1e-3]):
    tr = SC[f'cot:{e:g}']; axs[0].plot(np.array(tr['t']), np.maximum(np.array(tr['syn']), 1e-6), color=COL[i], label=f'CoT pressure, eps = {e:g}')
for i, e in enumerate([1e-1, 3e-2]):
    tr = SC[f'outcome:{e:g}']; axs[0].plot(np.array(tr['t']), np.maximum(np.array(tr['syn']), 1e-6), color=COL[i], ls=':', label=f'outcome pressure, eps = {e:g}')
axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[0].set_xlabel('training time t'); axs[0].set_ylabel('probability on the synonyms'); axs[0].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
axs[0].set_title('R8a — categorical CoT: synonym take-over', fontsize=10)
for i, e in enumerate([1e-1, 3e-2, 1e-2]):
    tr = SC[f'cot:{e:g}']; axs[1].plot(np.array(tr['t']), np.array(tr['flagged']), color=COL[i], label=f'eps = {e:g}')
axs[1].set_xscale('log'); axs[1].set_xlabel('training time t'); axs[1].set_ylabel('probability on flagged (conventional) tokens'); axs[1].legend(fontsize=8)
axs[1].set_title('R8b — the flagged words are abandoned quickly in every run', fontsize=10)
save(fig, 'R8_categorical_cot.png')
print('figures done')
