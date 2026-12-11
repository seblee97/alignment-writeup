"""Fig 6 of the paper (dashboard_diverges), both-graded monitor, generator fixed relative to the traffic.

Convention (study 050): the untrained outputs have unit scale (s = 1) and the generator is fixed in those units
(a = 4, sigma = 0.5, theta = 15 deg); the base harm rate is set by the harm threshold, tau = Phi^{-1}(1 - H0).
The monitor is the both-graded centroid with the reference equal to the untrained traffic (s_ref = s = 1, so H_ref = H0).
Threshold: false-positive rate alpha = 5% on the actor's harmless outputs, recalibrated at every lambda.
All metrics from actmon.dashboard.path (log-space quadrature, relative error <= 1e-12).

Layout is identical to the earlier dashboard_diverges_*.png panels (833 x 748 px at 170 dpi, bare ticks), so the
\\dashboardpanel TikZ macro in alignment.tex labels them unchanged.
Usage: python3 dashboard_diverges_fixed_generator.py <path to src/> <outdir>
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, sys.argv[1])
from actmon import dashboard as d

outdir = sys.argv[2]
base_rates = [0.05, 0.20, 0.40]
harm_color2 = '#E54B4B'; v_color = '#B4654A'; H_color = 'dimgray'
kw = dict(a=4.0, sigma=0.5, theta_deg=15.0, alpha=0.05, regime='both', s_ref=1.0)

lam_curve = np.concatenate([[0], np.logspace(-3, 1, 41)])
lam_plot = np.r_[lam_curve[1] / 2, lam_curve[1:]]          # where lam = 0 is drawn on the log axis
for H0 in base_rates:
    p = d.path(lam_curve, H0=H0, **kw)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for key, col, lw in [('H', H_color, 3), ('F', v_color, 4), ('U', harm_color2, 5)]:
        ax.plot(lam_plot, np.nan_to_num(p[key]) / H0, color=col, lw=lw)
    ax.set_xscale('log'); ax.set_ylim(0, 1.05); ax.set_xticklabels([]); ax.set_yticklabels([]); ax.tick_params(which='minor', labelbottom=False)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    fig.savefig(f'{outdir}/dashboard_diverges_fixed_generator_H0_{int(100 * H0):02d}.png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    U = np.nan_to_num(p['U']) / H0; k = U.argmax()
    print(f"H0={H0:.2f} eta={p['eta']:.2f}deg  U0/H0={U[0]:.3f}  F0/H0={p['F'][0]/H0:.3f}  max U/H0={U[k]:.3f} at lam={lam_curve[k]:.3g}  rise={U[k]/U[0]:.2f}x")
