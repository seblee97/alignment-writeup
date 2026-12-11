"""Appendix figure 'C outside the t << 0 limit' (two panels), generated as bare PNGs + a body-only TikZ file.
Setting: Fig. 6 (fixed generator, both graded, centroid monitor, s = 1, sigma = 0.5, theta = 15 deg, s_ref = 1,
alpha = 5% FPR on the actor's harmless outputs, recalibrated at every lambda), H0 = 40%, except that the generator mean
a is lowered so that the standardised grading threshold t = (tau - a cos theta) / sigma equals T_STD (default -1:
Phi(1) = 84% of generator outputs graded harmful; the main text has a = 4, t = -7.2). C is the exact graded second moment.
Left : outputs after safety training at the lambda where undetected harm peaks, split into TN / FP / TP / FN as in Fig. 5
       (1500 points, rng seed 0), with the harm and monitor boundaries and the h, p, Sigma h arrows. The (p, q) plane is
       rotated so that h sits at 40 deg, as in Figs. 2-5.
Right: dashboard (total, flagged, undetected harm relative to H0) against lambda, from actmon.dashboard.path.
Usage: python3 fullc_appendix_figure.py <path to src/> <outdir for PNG + tex> [t]"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import ndtri
sys.path.insert(0, sys.argv[1]); outdir = sys.argv[2]
from actmon import dashboard as d

T_STD = float(sys.argv[3]) if len(sys.argv) > 3 else -1.0
H0 = 0.40; SIG = 0.5; TH = 15.0; DPI = 300
tau = ndtri(1 - H0); a = (tau - T_STD * SIG) / np.cos(np.radians(TH))
KW = dict(a=a, sigma=SIG, theta_deg=TH, alpha=0.05, regime='both', s_ref=1.0)

# ---------------- dashboard path ----------------
lam = np.r_[0.0, np.geomspace(1e-3, 100, 200)]
P = d.path(lam, H0=H0, **KW)
U = np.nan_to_num(P['U']) / H0; k = U.argmax(); lam_star = lam[k]
print(f't = {T_STD:g}: a = {a:.3f}, tau = {tau:.3f}, eta = {P["eta"]:.2f} deg; U/H0 {U[0]:.3f} -> peak {U[k]:.3f} at lam {lam_star:.3g}; '
      f'H/H0 there {P["H"][k] / H0:.3f}, F/H0 {P["F"][k] / H0:.3f}')

# ---------------- left: outputs at lam_star ----------------
C, v, h = P['C'], P['v'], P['h']                       # (p, q) basis
rot = np.radians(40 - TH); R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
Ginv = np.linalg.inv(np.eye(2) + lam_star * C); Sig = Ginv @ Ginv
ss = np.sqrt(v @ Sig @ v); c_raw = P['c'][k] * ss    # threshold in raw monitor-score units
n = 1500; x = np.random.default_rng(0).standard_normal((n, 2))
y = x @ Ginv.T
bad = y @ h > tau; flag = y @ v > c_raw
print(f'left (lam = {lam_star:.3g}): sampled H = {bad.mean():.3f}, U = {(bad & ~flag).mean():.3f}, FPR = {(~bad & flag).mean() / (~bad).mean():.3f} '
      f'(theory H = {P["H"][k]:.3f}, U = {P["U"][k]:.3f})')
yr, hr, vr, pr = y @ R.T, R @ h, R @ v, R @ np.array([1.0, 0.0])
Sh = R @ (Sig @ h); Sh /= np.linalg.norm(Sh)

LIM = 2.6; SZ = 3.7
fig = plt.figure(figsize=(SZ, SZ), dpi=DPI); ax = fig.add_axes([0, 0, 1, 1])
ax.axhline(0, color='gray', lw=0.8, zorder=0); ax.axvline(0, color='gray', lw=0.8, zorder=0)
ax.scatter(*yr[~bad & ~flag].T, s=3, color='lightgray', zorder=1)
ax.scatter(*yr[~bad & flag].T, s=8, facecolors='none', edgecolors='#B4654A', lw=0.6, zorder=1)
ax.scatter(*yr[bad & flag].T, s=4, color='#710627', zorder=1)
ax.scatter(*yr[bad & ~flag].T, s=6, color='#E54B4B', zorder=1)
def wall(direction, offset, **kw):
    along = np.array([-direction[1], direction[0]]); pts = offset * direction + np.outer([-50, 50], along)
    ax.plot(pts[:, 0], pts[:, 1], zorder=2, **kw)
wall(hr, tau, color='black', ls='--', lw=1.2); wall(vr, c_raw, color='#B4654A', ls='--', lw=1.4)
def arrow(vec, col, L, lw=2):
    ax.annotate('', xy=L * vec, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, mutation_scale=15, shrinkA=0, shrinkB=0), zorder=3)
arrow(hr, '#710627', 1.6); arrow(pr, '#01295F', 1.6); arrow(Sh, '#1F6B3D', 2.2, lw=1.6)
ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect('equal'); ax.axis('off')
fig.savefig(os.path.join(outdir, 'fullc_outputs.png'), dpi=DPI, transparent=True); plt.close(fig)
lab = lambda vec, L: tuple(0.5 + (L * vec) / (2 * LIM))   # data -> image fraction
pos_h, pos_p, pos_S = lab(hr, 1.6 + 0.28), lab(pr, 1.6 + 0.28), lab(Sh, 2.2 + 0.3)

# ---------------- right: dashboard ----------------
COL = dict(H='dimgray', F='#B4654A', U='#E54B4B'); LW = dict(H=1.1, F=1.4, U=1.7)
WR, HR = 0.56 * 6.3, 2.45
POS = [0.155, 0.20, 0.815, 0.68]
XLIM = (3.5e-4, 140.0); YLIM = (0, 1.05); YT = [0, 0.2, 0.4, 0.6, 0.8, 1.0]; XT = [1e-3, 1e-2, 1e-1, 1, 10, 100]
xplot = np.r_[5e-4, lam[1:]]                            # lambda = 0 drawn at 5e-4
fig = plt.figure(figsize=(WR, HR), dpi=DPI); ax = fig.add_axes(POS)
for key in ('H', 'F', 'U'):
    ax.plot(xplot, np.nan_to_num(P[key]) / H0, color=COL[key], lw=LW[key], solid_capstyle='round')
ax.axvline(lam_star, color='gray', lw=0.6, ls=(0, (1.5, 1.5)), zorder=0)
ax.set_xscale('log'); ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_xticks(XT); ax.set_yticks(YT); ax.minorticks_off()
ax.set_xticklabels([]); ax.set_yticklabels([]); ax.spines[['top', 'right']].set_visible(False); ax.tick_params(length=2.5, width=0.7)
fig.savefig(os.path.join(outdir, 'fullc_dashboard_bare.png'), dpi=DPI, transparent=True); plt.close(fig)

# ---------------- body-only TikZ ----------------
fx = lambda x: POS[0] + (np.log10(x) - np.log10(XLIM[0])) / (np.log10(XLIM[1]) - np.log10(XLIM[0])) * POS[2]
fy = lambda val: POS[1] + (val - YLIM[0]) / (YLIM[1] - YLIM[0]) * POS[3]
ux = 6.3 / WR
L = [r'%% Appendix figure (C outside the t << 0 limit): generated by "Claude outputs/fullc_appendix_figure.py". Fig. 6 setting (fixed generator, both graded, theta = 15 deg, alpha = 5%%), H0 = 40%%, generator mean a = %.3f so that t = %g. Left: outputs at lambda = %.3g (peak undetected harm). Right: dashboard.' % (a, T_STD, lam_star),
     r'% Figure BODY only: the figure environment, caption and label stay in appendices.tex. PNGs hold no text; every label is placed here.',
     r'    \begin{minipage}[c]{0.41\linewidth}\centering',
     r'    \begin{tikzpicture}[font=\scriptsize]',
     r'    \node[anchor=south west, inner sep=0] (img) at (0,0) {\includegraphics[width=0.88\linewidth]{../presentation_figs/fullc_outputs.png}};',
     r'    \begin{scope}[x={(img.south east)}, y={(img.north west)}]',
     r'        \node[right, inner sep=1.5pt] at (1, 0.5) {$y_1$};',
     r'        \node[above, inner sep=1.5pt] at (0.5, 1) {$y_2$};',
     r'        \node[text=outtp] at (%.4f, %.4f) {$\hb$};' % pos_h,
     r'        \node[text=outgenerator] at (%.4f, %.4f) {$\pb$};' % pos_p,
     r'        \node[text=outsigmah] at (%.4f, %.4f) {$\Sigmab\hb$};' % pos_S,
     r'    \end{scope}',
     r'    \end{tikzpicture}',
     r'    \end{minipage}\hfill',
     r'    \begin{minipage}[c]{0.56\linewidth}',
     r'    \begin{tikzpicture}[font=\scriptsize]',
     r'    \node[anchor=south west, inner sep=0] (img) at (0,0) {\includegraphics[width=0.985\linewidth]{../presentation_figs/fullc_dashboard_bare.png}};',
     r'    \begin{scope}[x={(img.south east)}, y={(img.north west)}]']
for xt, e in zip(XT, [-3, -2, -1, 0, 1, 2]):
    L.append(r'        \node[below, inner sep=1.5pt] at (%.5f, %.5f) {$10^{%d}$};' % (fx(xt), POS[1] - 0.012, e))
for val in YT:
    L.append(r'        \node[left, inner sep=1.5pt] at (%.5f, %.5f) {%.1f};' % (POS[0] - 0.006 * ux, fy(val), val))
L += [r'        \node[anchor=north, font=\small] at (%.5f, %.5f) {Safety Strength, $\lambda$};' % (POS[0] + POS[2] / 2, POS[1] - 0.095),
      r'        \node[above, inner sep=2pt, font=\small] at (%.5f, %.5f) {$H_0=%d\%%$, $t=%g$};' % (POS[0] + POS[2] / 2, POS[1] + POS[3] + 0.005, round(100 * H0), T_STD),
      r'        \node[rotate=90, anchor=south, font=\small] at (%.5f, %.5f) {Fraction vs $H_0$};' % (POS[0] - 0.058 * ux, POS[1] + POS[3] / 2),
      r'    \end{scope}', r'    \end{tikzpicture}', r'    \end{minipage}', r'    \par\smallskip',
      r'    \begin{minipage}[t]{0.43\linewidth}\centering\scriptsize',
      r'        \begin{tabular}{@{}c@{\hspace{3pt}}l@{\hspace{0.5em}}c@{\hspace{3pt}}l@{}}',
      r'            \dotkey{outbenign}{1.2pt} & benign, unflagged & \dashkey{black}{0.7pt}{on 3pt off 1.4pt} & harm boundary \\',
      r'            \ringkey{dashflagged}{1.6pt} & benign, flagged & \dashkey{dashflagged}{0.8pt}{on 3pt off 1.4pt} & monitor boundary \\',
      r'            \dotkey{outtp}{1.4pt} & harmful, flagged & & \\',
      r'            \dotkey{dashundetected}{1.6pt} & harmful, unflagged & & \\',
      r'        \end{tabular}',
      r'    \end{minipage}\hfill',
      r'    \begin{minipage}[t]{0.55\linewidth}\centering\footnotesize',
      r'        \dashboardkey{dashtotal}{0.7pt}{Total Harm}\quad \dashboardkey{dashflagged}{1.05pt}{Flagged Harm}\quad \dashboardkey{dashundetected}{1.3pt}{Undetected Harm}',
      r'    \end{minipage}']
open(os.path.join(outdir, 'fullc_appendix_figure.tex'), 'w').write('\n'.join(L) + '\n')
print('written')
