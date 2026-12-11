"""Assemble notebook.ipynb for study 049 from scripts/text/*.md, with live check cells."""
import os, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..')
T = lambda f: open(os.path.join(HERE, 'text', f)).read()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
fig = lambda f: code(f"show('{f}')")
cells = [md(T('01_header.md')), md(T('02_setup.md')), md(T('03_theory.md')), md(T('04_results.md')),
         code("""import os, sys, json
import numpy as np
from scipy.stats import norm
from IPython.display import Image, display
sys.path.insert(0, os.path.abspath(os.path.join('..', '..', 'src')))
from actmon import goodhart as g
R = json.load(open('data/results.json'))
show = lambda f: display(Image(filename=os.path.join('figures', f)))
# figures and results.json are produced by scripts/run049.py (about 1 minute); the checks below are recomputed live.
C, v, h, t = g.plane()
print('exact C (p,q basis):', np.round(C, 4), ' monitor tilt eta = %.2f deg, t = %.2f' % (np.degrees(np.arctan2(v[1], v[0])), t))
mus = np.logspace(-4, 5, 400); eta = np.degrees(np.arctan2(v[1], v[0]))
G = g.solve(0.0, mus); cf = g.goodhart_closed(mus, 15.0, eta, 1.0)
print('closed forms (9)-(11) vs solver: max |d rho| = %.1e, max |d H| = %.1e' % (np.abs(G['rho'] - cf['rho']).max(), np.abs(G['H'] - cf['H']).max()))
lams = np.logspace(-3, 3, 61); kw = dict(regime='mixed', proto_C=True, monitor=np.array([1.0, 0.0]))
r = (1 + lams * 16.25) / (1 + lams * 0.25)
print('Proposition 2: max |rho_S(lam) - rho_G(r-1)| = %.1e' % np.abs(g.solve(lams, 0.0, **kw)['rho'] - g.solve(0.0, r - 1, **kw)['rho']).max())
print('Monte Carlo check (H0 = 30%):')
for row in R['mc_check']:
    print('  lam=%.2f mu=%5.1f  H %.4f/%.4f  recall %.4f/%.4f  U %.4f/%.4f (exact/MC)' % (row['lam'], row['mu'], row['H_exact'], row['H_mc'], row['recall_exact'], row['recall_mc'], row['U_exact'], row['U_mc']))
print('Lemma 1 by SGD (mu_fit, distance from family, effect size):', [(round(x['mu_fit'], 3), '%.1e' % x['rel_residual'], '%.3f' % x['rel_change_from_safety_only']) for x in R['lemma_check']])"""),
         fig('F0_setup_and_geometry.png'),
         md('*Reading F0.* Left: the two training signals. Blue (S): the actor sees the synthetic examples through their second moment $C$. Orange dashed (G): the actor is penalised by the monitor\'s score. Middle and right: untrained outputs (dotted circle, 2 sd) and trained outputs (filled ellipse, 2 sd) in the $p$–$q$ plane at comparable strength ($\\mu = a^2\\lambda$); the long arrow is the mean direction of surviving harm. The two pictures are the same to the eye.'),
         md(T('05_results_depth.md')), fig('F1_blind_spot_depth.png'),
         md('*Reading F1.* (a) Correlation between the monitor score and the harm score against the fraction of harm remaining (log scale; stronger training to the right), $H_0 = 15.9\\%$. (b) The same against raw strength. (c) Against relative task error with $m = 100$. The curves agree wherever undetected harm can rise and separate only in deep training.'),
         fig('F5_explicitness.png'),
         md('*Reading F5.* Angle of the mean surviving-harm direction from the explicit direction $p$, at $H_0 = 30\\%$. The G curve ends where G\'s harm floor is reached.'),
         md(T('06_results_U.md')), fig('F2_undetected_vs_harm.png'),
         md('*Reading F2.* Undetected harm relative to the untrained model against harm remaining, for three base rates. Below the base-rate threshold (left) all pressures lower $U$; above it (middle, right) all raise it first, by nearly the same amount. G\'s curve stops at its harm floor.'),
         fig('F3_base_rate_rule.png'),
         md('*Reading F3.* (a) The largest $U/U_0$ over all strengths, against the base harm rate: one rule for all pressures. (b) $U/U_0$ in the strong-training limit (strength $10^5$): safety training eventually removes everything (curves at the axis floor), training against the monitor leaves a permanent pool.'),
         fig('F4_lambda_mu_map.png'),
         md('*Reading F4.* $H_0 = 30\\%$. (a) $U/U_0$ over safety strength $\\lambda$ and monitor-penalty strength $\\mu$; solid contour $U = U_0$, dotted contours $H/H_0 = 0.5, 0.1, 0.01$. (b) The monitor–harm correlation. Total blindness ($\\rho \\approx 0$, dark) needs large $\\mu$ with little safety training, and occurs only once harm is near G\'s floor.'),
         md(T('07_results_finite.md')), fig('F6_deployed_vs_heldout.png'),
         md('*Reading F6.* $H_0 = 30\\%$, $m = 20$, 30 seeds, shaded ± 1 sd. Black: the deployed monitor (sample A); purple dashed: a held-out monitor from an independent sample B of the same generator. The vertical line marks where the seed-averaged harm reaches $H/H_0 = 0.1$. (d) Mean gap (held-out minus deployed) against strength: positive under G, negative when safety training shares the monitor\'s sample, zero with an independent safety sample.'),
         code("""for arm, rows in R['finite'].items():
    print(arm.ljust(9), '  '.join('H/H0=%s: rhoA %.3f rhoB %.3f' % (k, v['rhoA'], v['rhoB']) for k, v in rows.items() if k != 'end'),
          '| end: rhoA %.3f rhoB %.3f, held-out better in %.0f%% of seeds' % (rows['end']['rhoA'], rows['end']['rhoB'], 100 * rows['end']['frac_B_better']))
print('base-rate thresholds:', {k: (v['threshold_H0'], v.get('first_order_threshold_H0')) for k, v in R['base_rate'].items()})"""),
         md("""## Scoreboard of the expectations

| | Expectation | Outcome |
|---|---|---|
| E1 | Prototype monitor: S = G at $\\mu = r - 1$ plus uniform shrink | **Hit** (exact to $10^{-16}$) |
| E2 | G: $\\rho \\to 0$ permanently; S: transient dip to ≈ 0.48 | **Hit** (0.479 dip, 0.786 at cap; G $4\\times10^{-5}$) |
| E3 | G worse at matched harm | **Hit in sign; tiny** until $H/H_0 \\approx 0.1$ |
| E4 | Same base-rate threshold (±5 pts); larger worst-case rise under G | **Hit** (18% for all; first order 16.7 vs 16.5%; ×3.22 vs ×2.93 at 40%) |
| E5 | G removes more harm per task cost | **Partly**: same curve to ε ≈ 5%, G cheaper beyond, but floored |
| E6 | Deployed monitor blinded more than held-out under G; small gap under S | **Partly**: G gap +0.18 only in deep training; shared-sample S gives the *opposite* gap (−0.18) |"""),
         md(T('08_discussion.md')), md(T('09_assumptions.md')),
         md(T('10_appA.md')), md(T('11_appB.md'))]
nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(STUDY, 'notebook.ipynb'))
print('notebook written with', len(cells), 'cells')
