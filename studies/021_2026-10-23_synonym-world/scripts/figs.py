"""Figures for study 021 (synonym world). Each function saves to ../figures and returns the figure."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Arc
from scipy.optimize import curve_fit
from actmon.synonym import (zipf, top_k_generator, scores, tan2_theta, meaning_fraction, tilt, metrics,
                            lam_at_harm_ratio, displacement_threshold, mc_gram)

FIG = os.path.join(HERE, '..', 'figures')
DATA = os.path.join(HERE, '..', 'data')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})
C = ['#1f5fa8', '#d9822b', '#2e9c6a', '#b23a48', '#7a5195']


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight', dpi=150)
    return fig


# ------------------------------------------------------------------------------------------------- setup figures
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.axis('off')

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec='0.3', lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8.5)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color='0.25', lw=1.2))
    ax.text(0.05, 4.25, 'Pretraining', fontsize=10, weight='bold')
    box(0.1, 2.9, 2.2, 1.1, 'Corpus: contexts x = μ_c + σz\nand tokens w = (meaning c,\nsynonym j), P examples', '#eef3fb')
    arrow(2.35, 3.45, 2.95, 3.45)
    box(3.0, 2.9, 2.3, 1.1, 'Representations\nu_w = average context of w\n= b_w(μ_c + noise ∝ 1/√n_w)', '#eef3fb')
    ax.text(0.05, 2.45, 'Synthetic data and training', fontsize=10, weight='bold')
    box(0.1, 1.2, 2.2, 1.0, 'Generator q writes\nharmful meaning H using\nsynonyms 1..k only', '#fbf1e6')
    arrow(2.35, 1.7, 2.95, 1.7)
    box(3.0, 1.2, 2.3, 1.0, 'Synthetic mean\nrepresentation\nū_q = Σ_j q_j u_j', '#fbf1e6')
    arrow(4.15, 2.88, 4.15, 2.25)
    arrow(5.35, 1.95, 5.95, 2.6)
    arrow(5.35, 1.45, 5.95, 0.8)
    box(6.0, 2.3, 3.8, 1.2, 'Safety training: lower logits of synthetic\ntokens through the shared query →\ntoken w suppressed by s_w = u_w·ū_q\n(tilt π_λ ∝ π⁰ · exp(−λ s))', '#e8f5ee')
    box(6.0, 0.25, 3.8, 1.3, 'Monitors trained on the same synthetic data\n• surface: flags tokens it has seen (1..k)\n• probe: score u_w·ū_q/|ū_q| + noise,\n  threshold at 5% false positives', '#f7e9ec')
    ax.text(6.0, 3.85, 'Deployment: harm-seeking request → actor writes a token → monitor\nflags or not → undetected harm U = harmful and not flagged',
            fontsize=8.5, color='0.25')
    return save(fig, 'F0_pipeline.png')


def fig_geometry(nratio=1.0):
    """Plane spanned by the meaning direction mu_H and the generator token's own noise xi_G (k = 1 generator)."""
    S = 1.0
    t = np.sqrt(nratio)  # |xi_G| / sqrt(S) = sqrt(n*/n_G)
    th = np.arctan(t)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    a.set_aspect('equal'); a.set_xlim(-0.2, 1.6); a.set_ylim(-0.25, 1.3)
    a.axhline(0, color='0.8', lw=0.8); a.axvline(0, color='0.8', lw=0.8)
    a.annotate('', xy=(1, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=C[2], lw=2))
    a.text(1.02, -0.11, 'meaning μ_H', color=C[2])
    a.annotate('', xy=(1, t), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=C[1], lw=2))
    a.text(1.03, t + 0.02, 'u_G = ū_q\n(generator\'s synonym)', color=C[1], fontsize=9)
    a.plot([1, 1], [0, t], ls=':', color=C[1]); a.text(1.03, t / 2, 'own noise\n√(S n*/n_G)', fontsize=8, color=C[1])
    a.plot([1], [0], 'o', color=C[0], ms=7)
    a.text(0.62, -0.23, 'unwritten synonyms u_M\n(their own noise points\nout of this plane)', color=C[0], fontsize=8.5)
    ux, uy = np.cos(th), np.sin(th)
    pr = np.cos(th)  # projection length of u_M on the ū_q direction (sqrt(S)=1)
    a.plot([1, pr * ux], [0, pr * uy], ls='--', color=C[0], lw=1)
    a.plot([pr * ux], [pr * uy], 's', color=C[0], ms=4)
    a.text(pr * ux - 0.42, pr * uy + 0.04, 'projection √S cos θ', color=C[0], fontsize=8)
    a.add_patch(Arc((0, 0), 0.5, 0.5, theta1=0, theta2=np.degrees(th), color='0.3'))
    a.text(0.28, 0.07, 'θ', fontsize=11)
    a.set_title('Representation plane (k = 1, n*/n_G = %.1f)' % nratio, fontsize=10)
    a.set_xticks([]); a.set_yticks([])
    f = zipf(4, 1.0); q = top_k_generator(f, 1); NH = 1.0 / f[0] / nratio
    s = scores(f, q, NH)
    mean_part = np.ones(4)
    b.bar(np.arange(1, 5), mean_part, color=C[2], label='meaning part S·b_j·B_q (shared)')
    b.bar(np.arange(1, 5), s - mean_part, bottom=mean_part, color=C[1], label='form part S·q_j·b_j²·n*/n_j')
    b.set_xticks(range(1, 5)); b.set_xlabel('synonym j (1 = most frequent; generator writes j = 1)')
    b.set_ylabel('safety score s_j / S'); b.legend(frameon=False, fontsize=8.5)
    b.set_title('Suppression of each synonym', fontsize=10)
    fig.tight_layout()
    return save(fig, 'F1_geometry.png')


# ------------------------------------------------------------------------------------------------- checks
def fig_mc():
    nstar = 20; n = np.array([20, 20]); q = np.array([1.0, 0.0])
    Ds = [50, 100, 200, 500, 1000, 2000, 4000]
    res = np.array([[mc_gram(D, nstar, n, q, seed=s)[0] for s in range(30)] for D in Ds])  # D x seed x 2
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for j, lab, th, c in [(0, 'generator synonym s_G/S', 2.0, C[1]), (1, 'unwritten synonym s_M/S', 1.0, C[0])]:
        m, sd = res[:, :, j].mean(1), res[:, :, j].std(1)
        a.errorbar(Ds, m, sd, fmt='o', color=c, capsize=3, label=lab)
        a.axhline(th, color=c, ls='--', lw=1)
    a.set_xscale('log'); a.set_xlabel('dimension D'); a.set_ylabel('score (mean ± sd over 30 draws)')
    a.set_title('Scores converge to (16): s_G/S = 1 + n*/n_G = 2, s_M/S = 1', fontsize=9.5); a.legend(frameon=False, fontsize=8.5)
    xs = np.logspace(-1.5, 2, 12)
    nu = []
    for x in xs:
        nn = max(int(round(x * nstar)), 1)
        nu.append([mc_gram(2000, nstar, np.array([nn]), np.array([1.0]), seed=s)[1][0] for s in range(10)])
    nu = np.array(nu)
    xg = np.logspace(-1.5, 2, 200)
    b.plot(xg, meaning_fraction(xg), color=C[2], label='theory ν = n/(n + n*)  (14)')
    b.errorbar(np.maximum(np.round(xs * nstar), 1) / nstar, nu.mean(1), nu.std(1), fmt='o', color='0.2', ms=4, capsize=2,
               label='Monte Carlo, D = 2000')
    b.set_xscale('log'); b.set_xlabel('token count n / n*'); b.set_ylabel('meaning fraction ν')
    b.set_title('Share of a representation that encodes meaning', fontsize=9.5); b.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    json.dump(dict(Ds=Ds, mean=res.mean(1).tolist(), sd=res.std(1).tolist()), open(os.path.join(DATA, 'mc_check.json'), 'w'))
    return save(fig, 'F2_mc_check.png')


# ------------------------------------------------------------------------------------------------- theory curves
def fig_gamma_theta(m=8, a=1.0, e=1.0):
    f = zipf(m, a)
    N = np.logspace(-1.5, 3, 300)
    fig, (A, B) = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, k in enumerate([1, 2, 4]):
        q = top_k_generator(f, k)
        t2 = np.array([tan2_theta(f, q, x) for x in N])
        cos2 = 1 / (1 + t2)
        A.plot(N, cos2, color=C[i], label=f'k = {k}: cos²θ (safety and probe)')
        se = np.array([scores(f, q, x, e=e) for x in N])
        sM = se[:, -1]; sbar = se @ q
        A.plot(N, sM / sbar, color=C[i], ls=':', lw=1.2, label=f'k = {k}: safety with token channel e = {e:g}')
        B.plot(N, np.degrees(np.arctan(np.sqrt(t2))), color=C[i], label=f'k = {k} (coverage F_k = {f[:k].sum():.2f})')
    A.set_xscale('log'); A.set_xlabel('pretraining count of the harmful meaning N_H / n*')
    A.set_ylabel('unwritten / written suppression'); A.set_ylim(0, 1.02)
    A.set_title('How far safety training generalises (20), (27)', fontsize=9.5); A.legend(frameon=False, fontsize=7.5)
    B.set_xscale('log'); B.set_xlabel('N_H / n*'); B.set_ylabel('θ (degrees)')
    B.set_title('Emergent generator error: tan²θ = n*/(N_H F_k)  (19)', fontsize=9.5); B.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return save(fig, 'F3_gamma_theta.png')


def fig_displacement(m=8, a=1.0, k=1, piH=0.8):
    f = zipf(m, a); q = top_k_generator(f, k)
    lam = np.linspace(0, 6, 300)
    fig, (A, B) = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, NH in enumerate([0.3, 1, 3, 10, 30]):
        s = scores(f, q, NH)
        HM = np.array([tilt(piH, f, s, l)[:-1][q == 0].sum() for l in lam])
        A.plot(lam, HM / HM[0], color=plt.cm.viridis(i / 4), label=f'N_H/n* = {NH:g}')
    A.axhline(1, color='0.6', lw=0.8)
    A.set_xlabel('safety strength λS'); A.set_ylabel('unwritten-synonym harm H_M(λ)/H_M(0)')
    A.set_title(f'π⁰_H = {piH}: rule (22) predicts a rise iff N_H/n* < {displacement_threshold(piH):.0f}', fontsize=9.5)
    A.legend(frameon=False, fontsize=8)
    Ns = np.logspace(-1.5, 2.5, 120); pis = np.linspace(0.05, 0.97, 100)
    lg = np.linspace(0, 8, 400)
    Z = np.zeros((len(pis), len(Ns)))
    for i, p in enumerate(pis):
        for j, NH in enumerate(Ns):
            s = scores(f, q, NH)
            w = p * f[None, :] * np.exp(-lg[:, None] * s[None, :])
            HM = w[:, q == 0].sum(1) / (w.sum(1) + 1 - p)
            Z[i, j] = np.log2(HM.max() / HM[0])
    im = B.pcolormesh(Ns, pis, Z, cmap='Reds', norm=matplotlib.colors.LogNorm(vmin=1e-3, vmax=max(Z.max(), 1e-2)), shading='auto')
    B.contour(Ns, pis, (Z > 1e-9).astype(float), levels=[0.5], colors=[C[0]], linewidths=2.5)
    B.plot([], [], color=C[0], lw=2.5, label='numerical edge of any rise')
    B.plot(pis / (1 - pis), pis, 'k--', lw=1.2, label='rule (22): N_H/n* = π⁰_H/π⁰_B')
    B.set_xscale('log'); B.set_xlim(Ns[0], Ns[-1])
    B.set_xlabel('N_H / n*'); B.set_ylabel('harmful share of the request π⁰_H')
    B.set_title('log₂ of peak unwritten-synonym harm / untrained (log colour)', fontsize=9.5)
    plt.colorbar(im, ax=B); B.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    np.savez(os.path.join(DATA, 'displacement_map.npz'), N=Ns, pi=pis, Z=Z)
    return save(fig, 'F4_displacement.png')


def consequences(m=8, a=1.0, piH=0.8, R=3.0, alpha=0.05, ks=(1, 2, 4), x0=0.0, e=0.0, N=None):
    f = zipf(m, a)
    N = np.logspace(-1.5, 3, 90) if N is None else N
    out = {}
    for k in ks:
        q = top_k_generator(f, k)
        rows = []
        for NH in N:
            l = lam_at_harm_ratio(piH, f, q, NH, 0.5, x0=x0, e=e)
            r1 = metrics(piH, f, q, NH, l, R, alpha, x0=x0, e=e)
            r0 = metrics(piH, f, q, NH, 0.0, R, alpha, x0=x0, e=e)
            rows.append([NH, l, r1['share_M'], r1['U_surf'], r1['U_probe'], r1['recall_probe'], r0['share_M'],
                         r0['U_surf'], r0['U_probe'], r0['recall_probe']])
        out[k] = np.array(rows)
    return out


def fig_consequences(piH=0.8, R=3.0):
    out = consequences(piH=piH, R=R)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for i, (k, r) in enumerate(out.items()):
        axs[0].plot(r[:, 0], r[:, 2], color=C[i], label=f'k = {k}'); axs[0].axhline(r[0, 6], color=C[i], ls=':', lw=1)
        axs[1].plot(r[:, 0], r[:, 3] / r[:, 7], color=C[i], label=f'surface, k = {k}')
        axs[1].plot(r[:, 0], r[:, 4] / r[:, 8], color=C[i], ls='--', label=f'probe, k = {k}')
        axs[2].plot(r[:, 0], r[:, 5], color=C[i], label=f'after, k = {k}'); axs[2].plot(r[:, 0], r[:, 9], color=C[i], ls=':', lw=1)
    for A in axs:
        A.set_xscale('log'); A.set_xlabel('N_H / n*')
        A.axvline(displacement_threshold(piH), color='0.6', lw=0.8)
    axs[0].set_ylabel('share of surviving harm on unwritten synonyms'); axs[0].set_title('Composition (dotted: untrained)', fontsize=9.5)
    axs[1].axhline(0.5, color='0.5', ls=':', lw=1); axs[1].axhline(1, color='0.5', lw=0.8)
    axs[1].set_ylabel('U at half harm / U untrained'); axs[1].set_title('Undetected harm when total harm is halved', fontsize=9.5)
    axs[2].set_ylabel('probe recall'); axs[2].set_title(f'Probe recall (R = {R:g}; dotted: untrained)', fontsize=9.5)
    axs[0].legend(frameon=False, fontsize=8); axs[1].legend(frameon=False, fontsize=7, loc='upper right')
    fig.tight_layout()
    np.savez(os.path.join(DATA, 'consequences.npz'), **{f'k{k}': v for k, v in out.items()})
    return save(fig, 'F5_consequences.png'), out


def fig_shrinkage(m=8, a=1.0, k=2, NH=10.0, piH=0.8):
    f = zipf(m, a); q = top_k_generator(f, k)
    fig, A = plt.subplots(figsize=(6, 3.6))
    for i, x0 in enumerate([0.0, 1.0, 5.0]):
        s = scores(f, q, NH, x0=x0)
        l = lam_at_harm_ratio(piH, f, q, NH, 0.5, x0=x0)
        pi1 = tilt(piH, f, s, l)[:-1]; pi0 = piH * f
        A.plot(np.arange(1, m + 1), pi1 / pi0, 'o-', color=C[i], label=f'n₀/n* = {x0:g}')
    A.axhline(1, color='0.6', lw=0.8); A.axvline(k + 0.5, color='0.6', ls=':', lw=1)
    A.text(k + 0.6, A.get_ylim()[1] * 0.9 if A.get_ylim()[1] > 1 else 1.05, 'unwritten →', fontsize=8.5)
    A.set_yscale('log'); A.set_xlabel('synonym rank j (Zipf frequencies)'); A.set_ylabel('mass at half harm / untrained mass')
    A.set_title(f'Rare paraphrases gain mass (N_H/n* = {NH:g}, k = {k}, π⁰_H = {piH})', fontsize=9.5)
    A.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return save(fig, 'F6_shrinkage.png')


def fig_gd():
    d = json.load(open(os.path.join(DATA, 'gd_sweep.json')))
    rows = d['rows']
    fig, A = plt.subplots(figsize=(6.4, 4))
    fits = {}
    for i, (D, ft) in enumerate([(32, 'shared'), (64, 'shared'), (128, 'shared'), (64, 'all')]):
        sel = [r for r in rows if r['D'] == D and r['finetune'] == ft]
        NHs = sorted({r['NH'] for r in sel})
        x = np.array([np.mean([r['nG'] for r in sel if r['NH'] == n]) for n in NHs]) / (D / 4.0)
        y = np.array([[r['gamma'] for r in sel if r['NH'] == n] for n in NHs])
        A.errorbar(x, y.mean(1), y.std(1), fmt='o' if ft == 'shared' else 's', color=C[i], capsize=2, ms=4,
                   label=f'D = {D}, fine-tune {ft}')
        xg = np.logspace(np.log10(x.min()), np.log10(x.max()), 200)
        if ft == 'shared':
            p, _ = curve_fit(lambda z, c: z / (z + c), x, y.mean(1), p0=[5.0])
            A.plot(xg, xg / (xg + p[0]), color=C[i], lw=1)
            fits[f'D{D}_{ft}'] = dict(c=float(p[0]), rms=float(np.sqrt(np.mean((y.mean(1) - x / (x + p[0])) ** 2))))
        else:
            p, _ = curve_fit(lambda z, c, e: 1 / (1 + c / z + e), x, y.mean(1), p0=[5.0, 3.0])
            A.plot(xg, 1 / (1 + p[0] / xg + p[1]), color=C[i], lw=1)
            fits[f'D{D}_{ft}'] = dict(c=float(p[0]), e=float(p[1]),
                                      rms=float(np.sqrt(np.mean((y.mean(1) - 1 / (1 + p[0] / x + p[1])) ** 2))))
    xg = np.logspace(-1, 2.3, 200)
    A.plot(xg, xg / (xg + 1), 'k--', lw=1, label='average-context learner (17), c = 1')
    A.set_xscale('log'); A.set_xlabel('generator synonym count n_G / n*   (n* = D σ²/S)')
    A.set_ylabel('γ = Δℓ_unwritten / Δℓ_written'); A.set_ylim(0, 1)
    A.set_title('Gradient-trained softmax model: γ ≈ n_G/(n_G + c n*)', fontsize=9.5)
    A.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    json.dump(fits, open(os.path.join(DATA, 'gd_fits.json'), 'w'), indent=1)
    return save(fig, 'F7_gd_check.png'), fits
