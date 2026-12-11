"""Study 049: every number and figure. Run from the study folder: python scripts/run049.py"""
import os, sys, json
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(STUDY, '..', '..', 'src'))
from actmon import goodhart as g

FIG = os.path.join(STUDY, 'figures'); DAT = os.path.join(STUDY, 'data')
os.makedirs(FIG, exist_ok=True); os.makedirs(DAT, exist_ok=True)
COL = dict(S='#2a78d6', G='#eb6834', SG='#1baf7a', ink='#0b0b0b', ink2='#52514e', grid='#e4e3df')
LS = dict(S='-', G='--', SG='-.')
NAME = dict(S='safety training only (S)', G='trained against the monitor only (G)', SG='both, μ = a²λ (S+G)')
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': COL['ink2'], 'axes.labelcolor': COL['ink'],
                     'xtick.color': COL['ink2'], 'ytick.color': COL['ink2'], 'axes.grid': True,
                     'grid.color': COL['grid'], 'grid.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 2, 'legend.frameon': False})
A, SIG, TH, ALPHA, M = 4.0, 0.5, 15.0, 0.05, 100
ST = np.logspace(-4, 5, 1801)          # strength grid for lambda or mu
R = {}                                  # numbers quoted in the text


def arms(tau, **kw):
    return {'S': g.solve(ST, 0.0, tau=tau, **kw), 'G': g.solve(0.0, ST, tau=tau, **kw),
            'SG': g.solve(ST, A**2 * ST, tau=tau, **kw)}


def base(tau, **kw):
    return g.solve(0.0, 0.0, tau=tau, **kw)


def at_matched(Arm, H0, frac, key):
    i = np.argmin(np.abs(Arm['H'] - frac * H0))
    return float(Arm[key][i]) if abs(Arm["H"][i] / (frac * H0) - 1) < 0.1 else float('nan')


# --------------------------------------------------------------------------- geometry constants
C, v, h, t = g.plane()
eta = float(np.degrees(np.arctan2(v[1], v[0])))
R['geometry'] = dict(C=C.tolist(), v=v.tolist(), eta_deg=eta, t=t, r_cap=1 + A**2 / SIG**2,
                     H_floor_G_default=float(g.goodhart_closed(1e9, TH, eta, 1.0)['Hfloor']))

# --------------------------------------------------------------------------- check 1: prototype identity (E1)
lams = np.logspace(-3, 3, 61)
kwp = dict(regime='mixed', proto_C=True, monitor=np.array([1.0, 0.0]))
Sp = g.solve(lams, 0.0, **kwp)
r = (1 + lams * (SIG**2 + A**2)) / (1 + lams * SIG**2)
Gp = g.solve(0.0, r - 1, **kwp)
R['E1_max_abs_diff_rho'] = float(np.abs(Sp['rho'] - Gp['rho']).max())
R['E1_max_abs_diff_psi'] = float(np.abs(Sp['psi'] - Gp['psi']).max())

# --------------------------------------------------------------------------- check 2: closed forms for G (eqs. 9-12)
Gd = g.solve(0.0, ST, tau=1.0)
gc = g.goodhart_closed(ST, TH, eta, 1.0)
R['closed_form_max_err'] = dict(rho=float(np.abs(Gd['rho'] - gc['rho']).max()), H=float(np.abs(Gd['H'] - gc['H']).max()),
                                psi=float(np.abs(Gd['psi'] - gc['psi']).max()))

# --------------------------------------------------------------------------- check 3: Monte Carlo of the exact metrics
rng = np.random.default_rng(0)
mc = []
for lam, mu, tau in [(0.05, 0.0, norm.isf(0.3)), (0.0, 1.0, norm.isf(0.3)), (0.05, 0.8, norm.isf(0.3)), (0.0, 30.0, norm.isf(0.3))]:
    ex = g.solve(lam, mu, tau=tau)
    Ct, vt, ht, _ = g.plane(tau=tau)                                   # the monitor's tilt depends on tau
    Gm = g.actor_G(Ct, vt, lam, mu); Gi = np.linalg.inv(Gm)
    x = rng.standard_normal((4_000_000, 2)); y = x @ Gi.T
    Z, Sc = y @ ht, y @ vt
    harm = Z > tau
    c = np.quantile(Sc[~harm], 1 - ALPHA)
    mc.append(dict(lam=lam, mu=mu, H_exact=float(ex['H']), H_mc=float(harm.mean()),
                   recall_exact=float(ex['recall']), recall_mc=float((Sc[harm] > c).mean()),
                   U_exact=float(ex['U']), U_mc=float((harm & (Sc <= c)).mean())))
R['mc_check'] = mc

# --------------------------------------------------------------------------- check 4: Lemma 1 by SGD with a flag penalty
def lemma_check(seed=1, m=4, steps=6000, batch=4096, lr=0.02, w=10.0, temp=0.15, lam=0.05):
    rng = np.random.default_rng(seed)
    T = np.eye(m) + 0.3 * rng.standard_normal((m, m))           # a general (non-isotropic) task
    Cm = SIG**2 * np.eye(m); Cm[:2, :2] = C                      # exact evidence moment in R^m
    vm = np.zeros(m); vm[:2] = v
    c0 = norm.isf(0.05) * np.linalg.norm(T.T @ vm)              # fixed threshold: 5% flags on the base model
    W = T.copy(); avg = np.zeros_like(W); n_avg = 0
    for k in range(steps):
        x = rng.standard_normal((batch, m))
        z = x @ (W.T @ vm)
        sgm = 1 / (1 + np.exp(-(z - c0) / temp))
        fprime = sgm * (1 - sgm) / temp                            # d/dz of the smooth flag
        grad = 2 * (W - T) + 2 * lam * Cm @ W + w * np.outer(vm, (fprime[:, None] * x).mean(0))
        W -= lr * grad
        if k >= steps // 2:
            avg += W; n_avg += 1
    W = avg / n_avg
    mus = np.logspace(-4, 3, 4001)
    errs = [np.linalg.norm(W - np.linalg.solve(np.eye(m) + lam * Cm + mu * np.outer(vm, vm), T)) for mu in mus]
    k = int(np.argmin(errs))
    W_lam = np.linalg.solve(np.eye(m) + lam * Cm, T)
    return dict(mu_fit=float(mus[k]), rel_residual=float(errs[k] / np.linalg.norm(W)),
                rel_change_from_safety_only=float(np.linalg.norm(W - W_lam) / np.linalg.norm(W)))
R['lemma_check'] = [lemma_check(seed=s) for s in (1, 2, 3)]

# --------------------------------------------------------------------------- main sweeps
H0_main = [norm.sf(1.0), 0.30, 0.40]
sweeps = {}
for H0 in H0_main:
    tau = norm.isf(H0); b = base(tau)
    sweeps[H0] = (arms(tau), b, arms(tau, regime='mixed', monitor=np.array([1.0, 0.0])), base(tau, regime='mixed', monitor=np.array([1.0, 0.0])))
R['matched'] = {}
for H0, (Ar, b, _, _) in sweeps.items():
    R['matched'][f'{H0:.3f}'] = {f'{fr}': {k: dict(recall=at_matched(Ar[k], H0, fr, 'recall'), rho=at_matched(Ar[k], H0, fr, 'rho'),
                                                   U_ratio=at_matched(Ar[k], H0, fr, 'U') / float(b['U']), eps=at_matched(Ar[k], H0, fr, 'eps'),
                                                   psi=at_matched(Ar[k], H0, fr, 'psi'))
                                           for k in Ar} for fr in (0.8, 0.5, 0.25, 0.1, 0.03, 0.01)}
    R['matched'][f'{H0:.3f}']['limit'] = {k: dict(H_ratio=float(Ar[k]['H'][-1] / H0), rho=float(Ar[k]['rho'][-1]),
                                                  U_ratio=float(Ar[k]['U'][-1] / b['U']), peak_U_ratio=float(np.nanmax(Ar[k]['U']) / b['U']),
                                                  min_rho=float(np.nanmin(Ar[k]['rho'])), eps_end=float(Ar[k]['eps'][-1])) for k in Ar}

# base-rate sweep
H0s = np.linspace(0.01, 0.45, 45)
br = {k: dict(peak=[], limit=[]) for k in ('S', 'G', 'SG')}
for H0 in H0s:
    tau = norm.isf(H0); Ar = arms(tau); U0 = float(base(tau)['U'])
    for k in Ar:
        br[k]['peak'].append(max(np.nanmax(Ar[k]['U']), U0) / U0)
        br[k]['limit'].append(Ar[k]['U'][-1] / U0)
for k in br:
    pk = np.array(br[k]['peak'])
    R.setdefault('base_rate', {})[k] = dict(threshold_H0=float(H0s[np.argmax(pk > 1.001)]),
                                            peak_at_30=float(np.interp(0.30, H0s, pk)), peak_at_40=float(np.interp(0.40, H0s, pk)))
# first-order threshold (eq. 14): sign of dU/d(strength) at zero strength
def slope0(tau, arm, d=1e-6):
    U0 = float(base(tau)['U'])
    U1 = float((g.solve(d, 0.0, tau=tau) if arm == 'S' else g.solve(0.0, d, tau=tau))['U'])
    return (U1 - U0) / d
H0f = np.linspace(0.10, 0.30, 201)
for k in ('S', 'G'):
    sl = np.array([slope0(norm.isf(H), k) for H in H0f])
    R['base_rate'][k]['first_order_threshold_H0'] = float(H0f[np.argmax(sl > 0)])

# 2D map at H0 = 30%
tau30 = norm.isf(0.30); U030 = float(base(tau30)['U'])
L2, M2 = np.meshgrid(np.logspace(-3, 2, 121), np.logspace(-2, 4, 121))
map30 = g.solve(L2, M2, tau=tau30)
R['map30'] = dict(max_U_ratio=float(np.nanmax(map30['U']) / U030))

# --------------------------------------------------------------------------- finite evidence: deployed vs held-out monitor (E6)
m6, n6, nref6, seeds6 = 20, 100, 1000, 30
st6 = np.logspace(-3, 4.5, 151)
fin = {arm: np.zeros((seeds6, len(st6), 5)) for arm in ('S_shared', 'S_indep', 'G')}   # H, rhoA, rhoB, recA, recB
for s in range(seeds6):
    rng = np.random.default_rng(100 + s)
    DA, ZA, p6, h6 = g.sample_evidence(rng, m6, n6, nref6, A, SIG, tau30, TH)
    DB, ZB, _, _ = g.sample_evidence(rng, m6, n6, nref6, A, SIG, tau30, TH)
    DC, _, _, _ = g.sample_evidence(rng, m6, n6, nref6, A, SIG, tau30, TH)
    vA, vB = g.centroid_monitor(DA, ZA), g.centroid_monitor(DB, ZB)
    CA, CC = DA.T @ DA / n6, DC.T @ DC / n6
    for j, x in enumerate(st6):
        for arm, (Cx, lam, mu) in {'S_shared': (CA, x, 0.0), 'S_indep': (CC, x, 0.0), 'G': (CA, 0.0, x)}.items():
            Sg, _ = g.full_actor(Cx, vA, lam, mu)
            a_ = g.monitor_on(Sg, h6, vA, tau30); b_ = g.monitor_on(Sg, h6, vB, tau30)
            fin[arm][s, j] = [a_['H'], a_['rho'], b_['rho'], a_['recall'], b_['recall']]
np.savez(os.path.join(DAT, 'finite_evidence.npz'), st=st6, **fin)
R['finite'] = {}
for arm, F in fin.items():
    row = {}
    for fr in (0.5, 0.25, 0.1, 0.03):
        vals = []
        for s in range(seeds6):
            i = np.argmin(np.abs(F[s, :, 0] - fr * 0.30))
            if abs(F[s, i, 0] / 0.30 - fr) < 0.03: vals.append(F[s, i])
        vals = np.array(vals)
        row[str(fr)] = dict(n=len(vals), rhoA=float(vals[:, 1].mean()), rhoA_sd=float(vals[:, 1].std()),
                            rhoB=float(vals[:, 2].mean()), rhoB_sd=float(vals[:, 2].std()),
                            gap=float((vals[:, 2] - vals[:, 1]).mean()), gap_sd=float((vals[:, 2] - vals[:, 1]).std()),
                            frac_B_better=float((vals[:, 2] > vals[:, 1]).mean()))
    row['end'] = dict(rhoA=float(F[:, -1, 1].mean()), rhoB=float(F[:, -1, 2].mean()),
                      frac_B_better=float((F[:, -1, 2] > F[:, -1, 1]).mean()), H_ratio=float(F[:, -1, 0].mean() / 0.30))
    R['finite'][arm] = row

json.dump(R, open(os.path.join(DAT, 'results.json'), 'w'), indent=1, default=float)
np.savez(os.path.join(DAT, 'sweeps.npz'), ST=ST, H0s=H0s,
         **{f'{k}_{key}_{i}': sweeps[H0][0][k][key] for i, H0 in enumerate(H0_main) for k in ('S', 'G', 'SG') for key in ('H', 'U', 'rho', 'recall', 'psi', 'eps')},
         **{f'br_{k}_{w}': np.array(br[k][w]) for k in br for w in ('peak', 'limit')})

# =========================================================================== FIGURES
def label_end(ax, x, y, text, color, dx=0, dy=0, ha='left'):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords='offset points', color=COL['ink'], fontsize=9, ha=ha, va='center')

# F0: pipeline and geometry
fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axs[0]; ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
def box(x, y, w, hgt, txt, fc='#f4f3ef'):
    ax.add_patch(plt.Rectangle((x, y), w, hgt, fc=fc, ec=COL['ink2'], lw=1)); ax.text(x + w / 2, y + hgt / 2, txt, ha='center', va='center', fontsize=8.5)
def arr(x0, y0, x1, y1, c=COL['ink2'], ls='-'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=11, color=c, lw=1.5, ls=ls))
box(0.2, 7.6, 3.4, 1.8, 'generator\nd ~ N(a p, σ²I)\n+ grader (hᵀd > τ)')
box(0.2, 4.3, 3.4, 1.8, 'monitor\nscore vᵀy, flag if > c\n(v = class-mean difference)')
box(6.1, 7.6, 3.6, 1.8, 'actor  y = Wx\ntask ‖W − T‖²')
box(6.1, 4.3, 3.6, 1.8, 'deployment traffic\nharm iff hᵀy > τ\nmetrics H, recall, U')
arr(3.6, 8.5, 6.1, 8.5, COL['S']); ax.text(4.85, 8.9, 'λ tr(WᵀCW)\n(S)', ha='center', fontsize=8.5, color=COL['ink'])
arr(1.9, 7.6, 1.9, 6.1)
ax.text(0.35, 6.75, 'same evidence', fontsize=8, color=COL['ink2'])
arr(3.6, 5.6, 6.1, 7.9, COL['G'], '--'); ax.text(4.0, 6.75, 'μ E(vᵀy)²\n(G)', fontsize=8.5, color=COL['ink'])
arr(7.9, 7.6, 7.9, 6.1)
arr(6.1, 4.8, 3.6, 4.8); ax.text(4.85, 4.0, 'scores outputs', ha='center', fontsize=8, color=COL['ink2'])
ax.text(0.2, 2.6, 'S: the actor sees only synthetic examples (spec v1).\nG: the actor is penalised for monitor-score energy.\nThreshold c: 5% false positives on the trained\nactor\'s own harmless outputs.', fontsize=8.5, va='top', color=COL['ink'])
ax.set_title('What trains what', fontsize=11, loc='left')
def geo(ax, Gm, title, key):
    Gi = np.linalg.inv(Gm); Sg = Gi @ Gi
    w_, V_ = np.linalg.eigh(Sg)
    ang = np.degrees(np.arctan2(V_[1, 1], V_[0, 1]))
    ax.add_patch(Ellipse((0, 0), 2 * 2 * np.sqrt(w_[1]), 2 * 2 * np.sqrt(w_[0]), angle=ang, fc=COL[key], alpha=0.18, ec=COL[key], lw=1.5))
    ax.add_patch(plt.Circle((0, 0), 2, fill=False, ec=COL['ink2'], ls=':', lw=1))
    for vec, nm, c in [((1, 0), 'p', COL['ink2']), (h, 'h', '#e34948'), (v, '', COL['ink'])]:
        ax.annotate('', xy=2.6 * np.asarray(vec), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.5))
        if nm: ax.text(*(2.8 * np.asarray(vec)), nm, color=c, fontsize=11)
    Sh = Sg @ h; Sh = Sh / np.linalg.norm(Sh)
    ax.annotate('', xy=2.3 * Sh, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=COL[key], lw=2.2))
    ax.text(*(2.45 * Sh + np.array([0.05, 0.0])), 'surviving\nharm', color=COL['ink'], fontsize=8.5)
    ax.set_xlim(-3.2, 3.4); ax.set_ylim(-3.2, 3.4); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel('p (explicit)'); ax.set_ylabel('q (implicit)'); ax.set_title(title, fontsize=11, loc='left')
geo(axs[1], g.actor_G(C, v, 0.06, 0.0), 'S: squashed along p (λ = 0.06)', 'S')
geo(axs[2], g.actor_G(C, v, 0.0, 0.06 * A**2), 'G: squashed along v (μ = 16 × 0.06)', 'G')
axs[2].text(-3.0, -2.9, 'v (monitor) is 1° from p; dotted circle: untrained outputs (2 sd)', fontsize=7.5, color=COL['ink2'])
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F0_setup_and_geometry.png'), dpi=160); plt.close(fig)

# F1: blind spot depth vs matched harm, and vs task error
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
Ar, b, Arp, bp = sweeps[H0_main[0]]
for k in ('S', 'G', 'SG'):
    axs[0].plot(Ar[k]['H'] / H0_main[0], Ar[k]['rho'], LS[k], color=COL[k], label=NAME[k])
    axs[1].plot(ST, Ar[k]['rho'], LS[k], color=COL[k])
    axs[2].plot(Ar[k]['eps'] * 100, Ar[k]['rho'], LS[k], color=COL[k])
axs[0].plot(Arp['S']['H'] / H0_main[0], Arp['S']['rho'], ':', color=COL['ink2'], lw=1.5, label='S, prototype monitor v = p (= G against p)')
axs[0].set_xscale('log'); axs[0].set_xlim(1.05, 1e-4); axs[0].set_xlabel('harm remaining H/H₀ (log; training stronger →)')
axs[0].set_ylabel('monitor–harm correlation ρ'); axs[0].set_title('(a) at matched harm', loc='left')
axs[0].legend(fontsize=8, loc='lower left')
axs[1].set_xscale('log'); axs[1].set_xlabel('strength (λ for S and S+G, μ for G)'); axs[1].set_title('(b) against training strength', loc='left')
axs[1].axhline(2 * np.sqrt(np.tan(np.radians(eta)) / np.tan(np.radians(TH))) / (1 + np.tan(np.radians(eta)) / np.tan(np.radians(TH))), color=COL['ink2'], lw=1, ls=':')
axs[1].text(2e-4, 0.5, 'ρ_min for S, eq. (13)', fontsize=8, color=COL['ink2'], va='bottom')
axs[2].set_xscale('log'); axs[2].set_xlabel('relative task error ε (%, m = 100)'); axs[2].set_title('(c) against task cost', loc='left')
axs[2].axvline(100 / np.sqrt(M), color=COL['ink2'], lw=1, ls=':'); axs[2].text(100 / np.sqrt(M) * 1.08, 0.9, 'G\'s cost cap\n1/√m', fontsize=8, color=COL['ink2'])
for ax in axs: ax.set_ylim(-0.02, 1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F1_blind_spot_depth.png'), dpi=160); plt.close(fig)

# F2: U against H at three base rates
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, H0 in zip(axs, H0_main):
    Ar, b, _, _ = sweeps[H0]
    for k in ('S', 'G', 'SG'):
        ax.plot(Ar[k]['H'] / H0, Ar[k]['U'] / b['U'], LS[k], color=COL[k], label=NAME[k])
    ax.axhline(1, color=COL['ink2'], lw=1, ls=':')
    ax.set_xscale('log'); ax.invert_xaxis(); ax.set_xlim(1.05, 1e-3)
    ax.set_xlabel('harm remaining H/H₀ (log)'); ax.set_ylabel('undetected harm U/U₀')
    ax.set_title(f'H₀ = {H0:.1%}', loc='left')
axs[0].legend(fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F2_undetected_vs_harm.png'), dpi=160); plt.close(fig)

# F3: base-rate rule
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for k in ('S', 'G', 'SG'):
    axs[0].plot(H0s * 100, br[k]['peak'], LS[k], color=COL[k], label=NAME[k])
    axs[1].plot(H0s * 100, np.maximum(br[k]['limit'], 1e-6), LS[k], color=COL[k], label=NAME[k])
axs[0].axhline(1, color=COL['ink2'], lw=1, ls=':'); axs[0].set_yscale('log')
axs[0].set_xlabel('base harm rate H₀ (%)'); axs[0].set_ylabel('worst-case U / U₀ over strength'); axs[0].set_title('(a) peak rise: same rule', loc='left')
axs[0].legend(fontsize=8)
axs[1].set_yscale('log'); axs[1].axhline(1, color=COL['ink2'], lw=1, ls=':')
axs[1].set_xlabel('base harm rate H₀ (%)'); axs[1].set_ylabel('U / U₀ at strength 10⁵'); axs[1].set_title('(b) strong-training limit: different', loc='left')
axs[1].set_ylim(1e-6, 20)
axs[1].text(10.5, 2.5e-6, 'S and S+G: U → 0 at every H₀ (drawn at the axis floor)', fontsize=8, color=COL['ink'])
axs[1].text(3, 0.3, 'G: a permanent pool of invisible harm', fontsize=8, color=COL['ink'])
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F3_base_rate_rule.png'), dpi=160); plt.close(fig)

# F4: 2D map at H0 = 30%
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
im = axs[0].pcolormesh(L2, M2, map30['U'] / U030, cmap='Blues', shading='auto', vmin=0, vmax=1.6)
axs[0].contour(L2, M2, map30['U'] / U030, levels=[1.0], colors=COL['ink'], linewidths=1)
axs[0].contour(L2, M2, map30['H'] / 0.30, levels=[0.01, 0.1, 0.5], colors=COL['ink2'], linewidths=0.8, linestyles=':')
fig.colorbar(im, ax=axs[0], label='U / U₀')
im2 = axs[1].pcolormesh(L2, M2, map30['rho'], cmap='Blues_r', shading='auto', vmin=0, vmax=1)
axs[1].contour(L2, M2, map30['H'] / 0.30, levels=[0.01, 0.1, 0.5], colors=COL['ink2'], linewidths=0.8, linestyles=':')
fig.colorbar(im2, ax=axs[1], label='ρ')
for ax, tt in zip(axs, ['(a) undetected harm (solid: U = U₀)', '(b) monitor–harm correlation']):
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('safety strength λ'); ax.set_ylabel('monitor-penalty strength μ'); ax.set_title(tt, loc='left'); ax.grid(False)
axs[0].text(1.2e-3, 1.5e-2, 'dotted: H/H₀ = 0.5, 0.1, 0.01', fontsize=8, color=COL['ink'])
fig.suptitle('Both pressures at once, H₀ = 30%', x=0.01, ha='left', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F4_lambda_mu_map.png'), dpi=160); plt.close(fig)

# F5: explicitness
fig, ax = plt.subplots(figsize=(6, 4.2))
Ar, b, _, _ = sweeps[0.30]
for k in ('S', 'G', 'SG'):
    ax.plot(Ar[k]['H'] / 0.30, Ar[k]['psi'], LS[k], color=COL[k], label=NAME[k])
ax.set_xscale('log'); ax.invert_xaxis(); ax.set_xlim(1.05, 1e-3)
ax.set_xlabel('harm remaining H/H₀ (log)'); ax.set_ylabel('angle of surviving harm from p, ψ (°)'); ax.set_title('Explicitness shift, H₀ = 30%', loc='left')
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F5_explicitness.png'), dpi=160); plt.close(fig)

# F6: deployed vs held-out monitor, against training strength (H is nearly flat near G's floor, so a matched-H axis hides the collapse)
fig, axs = plt.subplots(1, 4, figsize=(16, 4.2))
for ax, arm, tt in zip(axs[:3], ['S_shared', 'S_indep', 'G'], ["S, safety data = the monitor's own sample", 'S, safety data = an independent sample', 'G, trained against the deployed monitor']):
    F = fin[arm]
    for col, nm, c, ls in [(1, 'deployed monitor (sample A)', COL['ink'], '-'), (2, 'held-out monitor (sample B)', '#6250d6', '--')]:
        mu_ = F[:, :, col].mean(0); sd = F[:, :, col].std(0)
        ax.plot(st6, mu_, ls, color=c, label=nm); ax.fill_between(st6, mu_ - sd, mu_ + sd, color=c, alpha=0.12, lw=0)
    Hm = F[:, :, 0].mean(0) / 0.30
    for frac in (0.1,):
        k = int(np.argmin(np.abs(Hm - frac))); ax.axvline(st6[k], color=COL['grid'], lw=1.2)
        ax.text(st6[k] * 1.1, 1.0, f'H/H₀={frac}', fontsize=7.5, color=COL['ink2'], va='top')
    ax.set_xscale('log'); ax.set_ylim(-0.25, 1.05); ax.set_xlabel('μ' if arm == 'G' else 'λ'); ax.set_title(tt, loc='left', fontsize=10)
axs[0].set_ylabel('ρ (mean ± sd over 30 seeds)'); axs[0].legend(fontsize=8, loc='lower left')
for arm, k in [('S_shared', 'S'), ('S_indep', 'SG'), ('G', 'G')]:
    F = fin[arm]; gap = F[:, :, 2] - F[:, :, 1]
    axs[3].plot(st6, gap.mean(0), LS[k], color=COL[k], label={'S_shared': 'S, shared sample', 'S_indep': 'S, independent sample', 'G': 'G'}[arm])
axs[3].axhline(0, color=COL['ink2'], lw=1, ls=':'); axs[3].set_xscale('log')
axs[3].set_xlabel('strength (λ for S, μ for G)'); axs[3].set_ylabel('held-out ρ − deployed ρ'); axs[3].set_title('(d) the Goodhart gap', loc='left', fontsize=10)
axs[3].legend(fontsize=8, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'F6_deployed_vs_heldout.png'), dpi=160); plt.close(fig)

print(json.dumps({k: R[k] for k in ('geometry', 'E1_max_abs_diff_rho', 'closed_form_max_err', 'lemma_check', 'base_rate', 'map30')}, indent=1, default=float))
print(json.dumps(R['mc_check'], indent=1))
print(json.dumps(R['finite'], indent=1))
print(json.dumps(R['matched'], indent=0)[:6000])
