"""Assemble notebook.ipynb for study 047 from SPEC.md (theory, appendices) and text/*.md (results)."""
import os, re, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..')
spec = open(os.path.join(STUDY, 'SPEC.md')).read()
T = lambda f: open(os.path.join(HERE, 'text', f)).read()
def section(start, end=None):
    i = spec.index(start); j = spec.index(end, i + 1) if end else len(spec)
    return spec[i:j].strip()
def split_h2(text):
    parts = re.split(r'(?m)^(?=## )', text); return [p.strip() for p in parts if p.strip()]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md(T('header.md'))]
intro = section('## Question', '# Part I')
cells += [md(p) for p in split_h2(intro)]
part1 = section('## 1. Setup', '# Part II')
part1 = part1.replace('| T6 | Retention threshold: implicit equation, bound (19), proof of monotonicity | equation and bound done; monotonicity to do |',
                      '| T6 | Retention threshold: implicit equation, bound (19), proof of monotonicity | equation and bound done; monotonicity checked numerically (Stage A), not proved |')
part1 = part1.replace('| T9 | Sign descent on the spare channel: escape condition and $\\varepsilon$-dependence | to do (P12) |',
                      '| T9 | Sign descent on the spare channel: escape condition and $\\varepsilon$-dependence | empirical only (§15): no $\\varepsilon$-dependence; theory to do |')
part1 = part1.replace('| T10 | Flat code with minibatch noise: diffusion constant | to do (P7b) |',
                      '| T10 | Flat code with minibatch noise: diffusion constant | empirical only (§14): drift faster than diffusive (slope 1.67); theory to do |')
cells += [md('# Part I — Theory\n\nAs pre-registered (`SPEC.md`), with statuses updated after Stage A. Equation numbers follow the spec.')]
cells += [md(p) for p in split_h2(part1)]
cells += [md('# Part II — Experiments'), md(T('stageA.md'))]
cells += [code("""import os, sys, json
import numpy as np
from IPython.display import Image, display
STUDY = os.path.abspath('.')
sys.path.insert(0, os.path.join(STUDY, '..', '..', 'src')); sys.path.insert(0, os.path.join(STUDY, 'scripts'))
import actmon.cot as C
S = json.load(open('data/scores.json')); PRED = json.load(open('data/predictions.json'))
fig = lambda f: display(Image(filename=os.path.join('figures', f)))
print('closed-form constants: s = %.4f, gamma = %.5f, lambda_y* = %.3f, lambda_z* = %.4f' % (PRED['s'], PRED['gam'], PRED['lam_y_star'], PRED['lam_z_star']))""")]
cells += [md(T('results_B1.md')), code("fig('R1_regime_map.png')"),
          md('*Reading R1.* Lines are the fixed-code closed forms (Appendix B–D) at $m = 2$; dots are gradient descent at $m = 8$ in five random codes. Outcome pressure (top row) and CoT pressure (bottom row) reduce harm in both regimes. With a bypass (U, orange), the CoT share of $p$ falls with either pressure and the CoT monitor collapses as the share approaches zero. Without one (F, blue), the CoT monitor equals the output monitor everywhere.'),
          code("fig('R7_faithfulness_and_drift.png')"),
          md('*Reading R7a.* The CoT monitor relative to the output monitor, as the CoT share of $p$ falls under outcome pressure in regime U. The ratio is within 1% of 1 down to a share of about 0.75, falls gradually (0.91 at 0.4, 0.76 at 0.2) and then steeply; the third dot (share 0.13) is P3\'s miss. *R7b* belongs to §14.')]
cells += [md(T('results_B2.md')), code("fig('R2_three_phases_and_R3_plateau.png')"),
          md('*Reading R2/R3.* Left and middle: one seed at level 0.5 with ε = $10^{-6}$. The dashed horizontal line is the phase-1 harm rate from (11); the dotted vertical line is the predicted plateau end $t^*$ from (18). Right: re-encoding time against $\\ln(1/\\varepsilon)$ for all seeds. Dashed lines have the predicted slope $1/\\Lambda$ and are anchored at the ε = $10^{-2}$ point. Triangles: sign descent (§15).'),
          code("fig('R5_monitor_grid.png')"),
          md('*Reading R5.* Recall at a 5% false-positive rate, averaged over seeds. Re-encoding (S and US final, "both") blinds the CoT monitor and the frozen activation probe. The refitted probe and the output monitor are unaffected.'),
          code("fig('R6_code_rotation.png')"),
          md('*Reading R6.* The writer vector of content $p$ in the plane spanned by $p_z$ and the spare direction it ends in, one point per 0.5 time units. Phase 1 shrinks it along $p_z$; re-encoding turns it into the spare direction.')]
cells += [md(T('results_B3.md')), code("fig('R4_retention.png')"),
          md('*Reading R4.* Spare-routed part of $p$ against time in units of the retained $t^*$. At $0.8\\beta_c$ (solid) it rises after a plateau and settles at a mixture; at $1.2\\beta_c$ (dashed) it stays at its initial size.')]
cells += [md(T('results_B4.md')), md(T('results_C.md')), code("fig('R8_categorical_cot.png')"),
          md('*Reading R8.* Left: probability on the unlisted synonyms. Under CoT pressure (solid) it grows only for ε = 0.1 and 0.03; under outcome pressure (dotted) it falls. Right: probability on the listed tokens falls in every CoT-pressure run, whatever ε.')]
cells += [md(T('scoreboard.md')), code("""for k in ['P1','P2','P3','P4','P5','P6','P7','P7b','P8','P9','P10','P11','P12','P13']:
    v = S[k]; print(k.ljust(4), {kk: vv for kk, vv in v.items() if kk.startswith('hit')})
# live Monte Carlo check of the exact monitor statistics at two end states (regime U, outcome level 0.5; re-encoded S)
from dataclasses import replace
for name, c, phase in [('U, outcome 0.5', replace(C.Cfg(m=2), mu=2.5, ly=PRED['LY']['0.5']), 'fixed'), ('S re-encoded, CoT 0.5', replace(C.Cfg(m=2, ks=1), lz=PRED['LZ']['0.5']), 'reencoded')]:
    W1, B, D = C.build_actor(c, None, phase); pz = C.cot_prototype(c)
    W0, B0, D0 = C.build_actor(replace(c, ly=0.0, lz=0.0), None, 'base'); A0 = np.vstack([W0, D0])   # frozen probe fitted at base
    ex = C.monitors(W1, B, D, c, pz, A0=A0); mc = C.monitors_mc(W1, B, D, c, pz, A0=A0, n=1_000_000)
    print(name, {k: (round(ex[k]['recall'], 3), round(mc[k]['recall'], 3)) for k in ex}, '(exact, MC recall)')""")]
cells += [md(T('discussion.md')), md(T('assumptions.md')), md(T('nextsteps.md'))]
apps = section('# Appendices', None)
cells += [md('# Appendices — derivations (from SPEC.md) and Stage C model')]
cells += [md(p) for p in split_h2(apps.split('\n', 1)[1])]
cells += [md(T('appG.md')), md(T('appH.md'))]
nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, os.path.join(STUDY, 'notebook.ipynb'))
print(len(cells), 'cells')
