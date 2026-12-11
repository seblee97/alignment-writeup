"""Assemble notebook.ipynb for study 050 from scripts/text/*.md, with live check cells."""
import os, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..')
T = lambda f: open(os.path.join(HERE, 'text', f)).read()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
fig = lambda f: code(f"show('{f}')")
cells = [
    md(T('01_header.md')),
    code("""import os, sys, json
import numpy as np
from IPython.display import Image, display
sys.path.insert(0, os.path.abspath(os.path.join('..', '..', 'src'))); sys.path.insert(0, os.path.abspath('scripts'))
from actmon import dashboard as d
from actmon.phase import regime_evidence
R = json.load(open('data/results.json')); G = np.load('data/grids.npz')
show = lambda f: display(Image(filename=os.path.join('figures', f)))
# Stored results come from scripts/run050.py and scripts/slope_check.py; the checks below are recomputed live."""),
    md(T('02_setup.md')), fig('F0_setup_geometry.png'),
    md('*Reading F0.* The plane spanned by the synthetic-harm direction $p$ and the harm direction $h$, at $H_0 = 30\\%$, $\\theta = 15^\\circ$. Green: the output cloud (2 standard deviations). Red: the harmful half-space $h^\\top y > \\tau$. Blue dashed: the recalibrated monitor threshold. Left, untrained; right, at the peak of undetected harm. Safety training squashes the cloud along $p$; the harmful outputs that survive sit along $q$, below the monitor line.'),
    md(T('03_theory.md')), md(T('04_results_U.md')),
    code("""print('curves:', R['n_curves'], ' shapes of U per grid:', R['census_U'])
print('initial slope vs shape:', {k: '%d/%d agree' % (v['agree'], v['n']) for k, v in R['slope_check'].items()})
print('curves with U0 < 1e-300:', R['n_tiny_U0'])
print('H0* at defaults: stored %.4f%%, live %.4f%%' % (100 * R['H0_star_default'],
      100 * __import__('scipy.optimize', fromlist=['brentq']).brentq(lambda H: d.initial_slope(H0=H), 0.1, 0.25, xtol=1e-8)))
p = d.path([0.0, 0.0565], H0=0.30)
print('worked example (H0=30%%): eta=%.2f deg, rho %.3f -> %.3f, c %.3f -> %.3f, U %.4f -> %.4f, F %.3f -> %.3f, flag %.3f -> %.3f'
      % (p['eta'], *p['rho'], *p['c'], *p['U'], *p['F'], *p['flag']))"""),
    md(T('05_results_onset.md')), fig('F1_threshold_and_onset.png'),
    md('*Reading F1.* (a) Initial slope of $\\ln U$ against the base rate at the defaults; it crosses zero once, at $H_0^*$. (b) Size of the hump against the distance above the threshold (log–log): exact points, the quadratic prediction $s^2/2k$ of (10), and a slope-2 guide. (c) Labelled outputs per model needed to detect the hump, eq. (12).'),
    code("""for k, o in R['onset_points'].items():
    print('eps = %5.1f pt: max U/U0 - 1 = %.3g, audit n = %.3g per model' % (100 * float(k), o['delta'], o['n_audit']))
print('fitted exponents: height %.3f, location %.3f' % (R['onset_exponent'], R['onset_lam_exponent']))"""),
    md(T('06_results_phase.md')), fig('F3_phase_H0_theta.png'),
    md('*Reading F3.* Colour: $\\log_{10}$ of the hump height $\\max_\\lambda U/U_0$ (white: monotone fall; saturated above ×10). Orange: the exact threshold $H_0^*(\\theta)$ for both grading regimes (they nearly coincide). Dotted: contours of the audit size (12) needed to see the hump, $10^8$, $10^6$, $10^4$ outputs per model.'),
    fig('F4_phase_sharpness_alpha.png'),
    md('*Reading F4.* As F3, along (a) the generator sharpness $a/\\sigma$ and (b) the flag budget $\\alpha$, at $\\theta = 15^\\circ$.'),
    code("""for k in ('theta_both', 'theta_mixed', 'sharp', 'alpha'):
    t = 100 * G['thr_' + k]
    print('%-12s threshold H0*: first %.2f%%, min %.2f%%, last %.2f%%' % (k, t[0], np.nanmin(t), t[-1]))
print('largest gap between regimes: %.2f pt' % (100 * np.nanmax(np.abs(G['thr_theta_both'] - G['thr_theta_mixed']))))"""),
    md(T('07_results_dashboard.md')), fig('F5_dashboard_at_peak.png'),
    md('*Reading F5.* (a) Every metric relative to the untrained model along the safety path at $H_0 = 30\\%$, $\\theta = 15^\\circ$. Dashed: peak of $U$; dotted: $U$ back at $U_0$. (b) Flagged harm at the peak of $U$ across all hump curves; dashed lines at the 10th and 90th percentiles.'),
    code("""print({k: round(v, 3) for k, v in R['peak30'].items()})
print({k: round(v, 3) for k, v in R['F_at_peak_hump_region'].items()})"""),
    md(T('08_results_rebound.md')), fig('F6_flagged_rebound.png'),
    md('*Reading F6.* (a) Where the flag rate falls, rises and falls again (colour: rise above the dip), both graded. Inside the black contour it rises above its untrained value. Blue: the threshold for $U$; left of it, $U$ falls monotonically, yet the flags can still rebound at large $\\theta$. (b) An example. (c) The monitor–harm correlation along the same path for the two regimes.'),
    code("""print(R['rebound']['theta_both']); print(R['rebound']['theta_mixed']); print(R['rebound_example'])
# Live check for section 2.5: a rebound needs a recovering monitor-harm correlation
import run050 as R5
from scipy.stats import norm
for reg in ('both', 'mixed'):
    fl = G['theta_' + reg + '__shapeFlag'].astype(str); n_rec = n_reb = n_reb_rec = 0; recs = []
    for i, th in enumerate(G['THETAS']):
        hh = np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])
        for j, H in enumerate(G['H0S']):
            tau = norm.isf(H)
            C, v, _ = regime_evidence(4.0, 0.5, tau, np.radians(th), 1.0, reg)
            le = R5.lam_end(dict(a=4.0, sigma=0.5, theta_deg=th, regime=reg, tau=tau))
            rho = d.moments(np.asarray(C), np.asarray(v), hh, np.r_[0, np.geomspace(1e-7 * le, le, 400)])[2]
            rec = np.max(rho - np.minimum.accumulate(rho)) > 1e-12; reb = fl[i, j].startswith('DU')
            n_rec += rec; n_reb += reb; n_reb_rec += reb and rec
            if rec: recs.append(np.max(rho - np.minimum.accumulate(rho)))
    print('%-5s: cells with recovering rho %d (median recovery %.3f, max %.3f); rebound cells %d, of which with recovering rho %d'
          % (reg, n_rec, np.median(recs), np.max(recs), n_reb, n_reb_rec))"""),
    md(T('09_scoreboard.md')), md(T('10_discussion.md')), md(T('11_assumptions.md')), md(T('12_next.md')),
    md(T('13_appA.md')),
]
nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(STUDY, 'notebook.ipynb'))
print('notebook written with', len(cells), 'cells')
