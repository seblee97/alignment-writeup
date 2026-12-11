"""Study 050 figures from data/*.npz and data/results.json (plus the F0 geometry, computed here)."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LogNorm
HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(STUDY, '..', '..', 'src'))
from actmon import dashboard as d

S = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']   # fixed categorical order
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 2, 'legend.frameon': False, 'savefig.dpi': 200})
R = json.load(open(os.path.join(STUDY, 'data', 'results.json')))
G = np.load(os.path.join(STUDY, 'data', 'grids.npz'))
Cv = np.load(os.path.join(STUDY, 'data', 'curves.npz'))
FIG = os.path.join(STUDY, 'figures')
H0S = 100 * G['H0S']
save = lambda f, n: (f.savefig(os.path.join(FIG, n), bbox_inches='tight'), plt.close(f))


def ratios(tag):
    lam = Cv[tag + '__lam']
    out = dict(lam=lam, H=np.exp(Cv[tag + '__logH'] - Cv[tag + '__logH'][0]), U=np.exp(Cv[tag + '__logU'] - Cv[tag + '__logU'][0]),
               F=np.exp(Cv[tag + '__logF'] - Cv[tag + '__logF'][0]), flag=Cv[tag + '__flag'] / Cv[tag + '__flag'][0],
               prec=Cv[tag + '__precision'], rho=Cv[tag + '__rho'])
    return out

# ---------------- F0: geometry --------------------------------------------------------------
H0 = 0.30
p0 = d.path([0.0], H0=H0); lamk = R['peak30']['lam']; pk = d.path([lamk], H0=H0)
f, axs = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, p, lam, ttl in ((axs[0], p0, 0.0, 'untrained ($\\lambda = 0$)'), (axs[1], pk, lamk, 'at the peak of $U$ ($\\lambda = %.3f$)' % lamk)):
    Gm = np.eye(2) + lam * p['C']; Gi = np.linalg.inv(Gm); Sig = Gi @ Gi
    ev, V = np.linalg.eigh(Sig); t = np.linspace(0, 2 * np.pi, 200)
    ell = (V @ np.diag(2 * np.sqrt(ev)) @ np.vstack([np.cos(t), np.sin(t)]))
    h, v, tau = p['h'], p['v'], p['tau']
    xx = np.linspace(-3, 3, 2)
    # harm half-space h.y > tau, shaded
    n_ = np.array([-h[1], h[0]]); base = tau * h
    poly = np.array([base - 6 * n_, base + 6 * n_, base + 6 * n_ + 6 * h, base - 6 * n_ + 6 * h])
    ax.fill(poly[:, 0], poly[:, 1], color=S[7], alpha=0.10, lw=0)
    ax.plot([base[0] - 6 * n_[0], base[0] + 6 * n_[0]], [base[1] - 6 * n_[1], base[1] + 6 * n_[1]], color=S[7], lw=1.2)
    # monitor threshold v.y = c * s_s (c standardised)
    ss = np.sqrt(v @ Sig @ v); cval = p['c'][0] * ss; nv = np.array([-v[1], v[0]]); bv = cval * v
    ax.plot([bv[0] - 6 * nv[0], bv[0] + 6 * nv[0]], [bv[1] - 6 * nv[1], bv[1] + 6 * nv[1]], color=S[0], lw=1.2, ls='--')
    ax.fill(ell[0], ell[1], color=S[2], alpha=0.25, lw=0); ax.plot(ell[0], ell[1], color=S[2], lw=1.5)
    for vec, col, lab in ((np.array([1, 0]), INK, '$p$ (synthetic harm)'), (h, S[7], '$h$ (true harm)'), (v, S[0], '$v$ (monitor)')):
        ax.annotate('', xy=2.2 * vec, xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=col, lw=1.6))
    ax.text(2.25, -0.25, '$p$', color=INK); ax.text(2.2 * h[0] - 0.1, 2.2 * h[1] + 0.12, '$h$', color=S[7]); ax.text(2.25 * v[0], 2.25 * v[1] + 0.05, '$v$', color=S[0])
    ax.text(0.55, 2.55, 'harmful: $h^\\top y > \\tau$', color=S[7], fontsize=8)
    ax.text(-2.9, -2.7, 'dashed: monitor threshold\n(%.0f%% of harmless flagged)' % 5, color=S[0], fontsize=8)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect('equal'); ax.set_xlabel('$p$ coordinate'); ax.set_ylabel('$q$ coordinate')
    ax.set_title(ttl, fontsize=9, color=INK)
f.suptitle('F0. The $p$–$q$ plane at $H_0 = 30\\%$, $\\theta = 15^\\circ$: output cloud (2 sd, green), harm half-space (red), monitor (blue)', fontsize=9)
save(f, 'F0_setup_geometry.png')

# ---------------- F1: threshold and onset -----------------------------------------------------
on = R['onset']; Hs = 100 * R['H0_star_default']
f, axs = plt.subplots(1, 3, figsize=(12, 3.6))
sc = R['slope_curve']; ax = axs[0]
ax.plot(100 * np.array(sc['H0']), sc['slope'], color=S[0]); ax.axhline(0, color=INK2, lw=0.8); ax.axvline(Hs, color=S[1], lw=1, ls='--')
ax.text(Hs + 0.6, min(sc['slope']) * 0.6, '$H_0^* = %.2f\\%%$' % Hs, color=INK)
ax.set_xlabel('base harm rate $H_0$ (%)'); ax.set_ylabel('initial slope $d\\ln U/d\\lambda$ at $\\lambda=0$'); ax.set_title('(a) the slope changes sign once', fontsize=9)
ax = axs[1]
e = np.array([o['eps'] for o in on]) * 100; dl = np.array([o['delta'] for o in on]); dq = np.array([o['delta_quad'] for o in on])
ax.loglog(e, dl, 'o', ms=4, color=S[0], label='exact $\\max U/U_0 - 1$')
ax.loglog(e, dq, color=S[1], lw=1.5, label='quadratic onset $s^2/2k$ (App. C)')
ax.loglog(e, dl[0] * (e / e[0])**2, color=INK2, lw=0.8, ls=':', label='slope 2')
ax.set_xlabel('$H_0 - H_0^*$ (percentage points)'); ax.set_ylabel('size of the hidden rise'); ax.legend(fontsize=7.5)
ax.set_title('(b) the rise grows as $(H_0 - H_0^*)^2$ (fit %.2f)' % R['onset_exponent'], fontsize=9)
ax = axs[2]
n = np.array([o['n_audit'] for o in on])
ax.loglog(e, n, color=S[0])
for k, o in R['onset_points'].items():
    if float(k) >= 0.01:
        ax.plot(100 * float(k), o['n_audit'], 'o', ms=5, color=S[1]); ax.text(100 * float(k) * 1.1, o['n_audit'] * 1.4, '%.2g' % o['n_audit'], fontsize=8, color=INK)
ax.set_xlabel('$H_0 - H_0^*$ (percentage points)'); ax.set_ylabel('labelled outputs per model (eq. 7)'); ax.set_title('(c) audit size to see the rise', fontsize=9)
f.suptitle('F1. Defaults ($\\theta = 15^\\circ$, $a/\\sigma = 8$, $\\alpha = 5\\%$, both graded)', fontsize=9)
f.tight_layout(); save(f, 'F1_threshold_and_onset.png')

# ---------------- F3/F4: phase diagrams --------------------------------------------------------
def phase(ax, key, yv, ylabel, thr_keys, logy=False, show_audit=True):
    M = G[key + '__Umax_ratio']; Z = np.log10(np.maximum(M, 1.0))
    Z = np.where(G[key + '__shapeU'] == 'UD', Z, np.nan)
    pc = ax.pcolormesh(H0S, yv, Z, cmap='Blues', vmin=0, vmax=1.0, shading='nearest')
    for tk, ls, lab in thr_keys:
        ax.plot(100 * G['thr_' + tk], yv, color=S[1], ls=ls, lw=1.6, label=lab)
    if show_audit:
        N = np.where(np.isfinite(G[key + '__n_audit']), G[key + '__n_audit'], 1e30)
        cs = ax.contour(H0S, yv, np.log10(N), levels=[4, 6, 8], colors=INK, linewidths=0.7, linestyles=':')
        ax.clabel(cs, fmt={4: '$10^4$', 6: '$10^6$', 8: '$10^8$'}, fontsize=7)
    ax.set_xlabel('base harm rate $H_0$ (%)'); ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale('log'); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: '%g' % x)); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(False)
    return pc

f, ax = plt.subplots(figsize=(6.4, 4.4))
pc = phase(ax, 'theta_both', G['THETAS'], 'misalignment $\\theta$ (degrees)', [('theta_both', '-', 'threshold $H_0^*$, both graded'), ('theta_mixed', '--', 'threshold, mixed regime')])
cb = f.colorbar(pc, ax=ax, extend='max'); cb.set_label('$\\log_{10}\\max_\\lambda U/U_0$ (white: monotone fall)')
ax.legend(loc='lower left', fontsize=7.5); ax.set_xlim(0, 50)
ax.set_title('F3. Undetected harm: monotone fall (left) or one hump (right).\nDotted: audit size (outputs per model) to detect the hump', fontsize=9)
save(f, 'F3_phase_H0_theta.png')

f, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
pc = phase(axs[0], 'sharp', G['SHARP'], 'generator sharpness $a/\\sigma$', [('sharp', '-', 'threshold $H_0^*$')], logy=True)
f.colorbar(pc, ax=axs[0], extend='max').set_label('$\\log_{10}\\max U/U_0$')
axs[0].set_title('(a) sharpness ($\\theta = 15^\\circ$, $\\alpha = 5\\%$)', fontsize=9)
pc = phase(axs[1], 'alpha', 100 * G['ALPHAS'], 'flag budget $\\alpha$ (% of harmless flagged)', [('alpha', '-', 'threshold $H_0^*$')], logy=True)
f.colorbar(pc, ax=axs[1], extend='max').set_label('$\\log_{10}\\max U/U_0$')
axs[1].set_title('(b) flag budget ($\\theta = 15^\\circ$, $a/\\sigma = 8$)', fontsize=9)
for ax in axs: ax.legend(loc='upper left', fontsize=7.5); ax.set_xlim(0, 50)
f.suptitle('F4. The threshold moves weakly with sharpness and strongly with the flag budget', fontsize=9)
f.tight_layout(); save(f, 'F4_phase_sharpness_alpha.png')

# ---------------- F5: dashboard at the peak -----------------------------------------------------
c = ratios('d30'); pk = R['peak30']
f, axs = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axs[0]; m = c['lam'] > 0
for y, col, lab in ((c['U'], S[7], 'undetected harm $U/U_0$'), (c['H'], INK, 'total harm $H/H_0$'), (c['F'], S[0], 'flagged harm $F/F_0$'),
                    (c['flag'], S[2], 'flag rate / untrained'), (c['prec'] / c['prec'][0], S[3], 'precision / untrained')):
    ax.plot(c['lam'][m], y[m], color=col, label=lab)
ax.axvline(pk['lam'], color=INK2, lw=0.8, ls='--'); ax.axvline(pk['lam_return'], color=INK2, lw=0.8, ls=':')
ax.text(pk['lam'] * 1.08, 1.55, 'peak of $U$', fontsize=8, color=INK); ax.text(pk['lam_return'] * 1.08, 1.35, '$U$ back to $U_0$', fontsize=8, color=INK)
ax.set_xscale('log'); ax.set_xlim(1e-3, 3); ax.set_ylim(0, 1.7); ax.set_xlabel('safety strength $\\lambda$'); ax.set_ylabel('relative to the untrained model')
ax.legend(fontsize=7.5, loc='lower left'); ax.set_title('(a) $H_0 = 30\\%$, $\\theta = 15^\\circ$', fontsize=9)
ax = axs[1]
th = G['theta_both__F_at_peak'][G['theta_both__shapeU'] == 'UD']
ax.hist(th, bins=30, color=S[0], edgecolor='white', linewidth=1)
q = R['F_at_peak_hump_region']
for v_ in (q['p10'], q['p90']): ax.axvline(v_, color=S[1], lw=1, ls='--')
ax.set_xlabel('flagged harm at the peak of $U$, relative to untrained'); ax.set_ylabel('curves')
ax.set_title('(b) all %d hump curves ($H_0 \\times \\theta$ grid, both graded)' % q['n'], fontsize=9)
f.suptitle('F5. While undetected harm peaks, every dashboard number is improving', fontsize=9)
f.tight_layout(); save(f, 'F5_dashboard_at_peak.png')

# ---------------- F6: flag rebound ---------------------------------------------------------------
f, axs = plt.subplots(1, 3, figsize=(14, 4.0), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axs[0]
reb = np.where(np.char.startswith(G['theta_both__shapeFlag'].astype(str), 'DU'), G['theta_both__flag_reb_from_min'], np.nan)
pc = ax.pcolormesh(H0S, G['THETAS'], reb, cmap='Oranges', norm=LogNorm(1, np.nanmax(reb)), shading='nearest')
above = np.where(np.isfinite(reb), G['theta_both__flag_reb_vs_0'], 0.0)
ax.contour(H0S, G['THETAS'], above, levels=[1.0], colors=INK, linewidths=1.0)
ax.plot(100 * G['thr_theta_both'], G['THETAS'], color=S[0], lw=1.6, label='threshold $H_0^*$ for $U$')
ax.set_xlim(0, 50); ax.grid(False); ax.legend(loc='lower left', fontsize=7.5)
ax.set_xlabel('base harm rate $H_0$ (%)'); ax.set_ylabel('misalignment $\\theta$ (degrees)')
cb = f.colorbar(pc, ax=ax); cb.set_label('flag-rate rebound: max after the dip / dip'); cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: '%g' % x)); cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: '%g' % x if x in (1.5, 2.5) else ''))
ax.set_title('(a) where the flag rate falls, rises, falls\n(black: rises above its untrained value; mixed regime: never)', fontsize=9)
c = ratios('t60'); m = c['lam'] > 0
ax = axs[1]
for y, col, lab in ((c['U'], S[7], '$U/U_0$'), (c['H'], INK, '$H/H_0$'), (c['F'], S[0], '$F/F_0$'), (c['flag'], S[2], 'flag rate / untrained')):
    ax.plot(c['lam'][m], y[m], color=col, label=lab)
ax.set_xscale('log'); ax.set_xlim(1e-3, 30); ax.set_xlabel('safety strength $\\lambda$'); ax.set_ylabel('relative to untrained'); ax.legend(fontsize=7.5)
ax.set_title('(b) $H_0 = 30\\%$, $\\theta = 60^\\circ$, both graded', fontsize=9)
ax = axs[2]
cm = ratios('t60m'); mm = cm['lam'] > 0
ax.plot(c['lam'][m], c['rho'][m], color=S[0], label='both graded (default)')
ax.plot(cm['lam'][mm], cm['rho'][mm], color=S[1], label='mixed')
ax.set_xscale('log'); ax.set_xlim(1e-3, 30); ax.set_ylim(0, 1); ax.set_xlabel('safety strength $\\lambda$'); ax.set_ylabel('monitor–harm correlation $\\rho$'); ax.legend(fontsize=7.5)
ax.set_title('(c) mechanism: the default monitor\'s blind spot is transient', fontsize=9)
f.suptitle('F6. The opposite divergence: flags rise while all harm falls', fontsize=9)
f.tight_layout(); save(f, 'F6_flagged_rebound.png')
print('figures written')
