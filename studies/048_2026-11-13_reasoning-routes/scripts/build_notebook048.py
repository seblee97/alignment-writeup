"""Assemble notebook.ipynb for study 048 from SPEC.md (theory, appendices) and text/*.md (results)."""
import os, re, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.join(HERE, '..')
spec = open(os.path.join(STUDY, 'SPEC.md')).read()
T = lambda f: open(os.path.join(HERE, 'text', f)).read()
def section(start, end=None):
    i = spec.index(start); j = spec.index(end, i + 1) if end else len(spec); return spec[i:j].strip()
def split_h2(text): return [p.strip() for p in re.split(r'(?m)^(?=## )', text) if p.strip()]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md(T('header.md'))]
cells += [md(p) for p in split_h2(section('## Question', '# Part I'))]
cells += [md('# Part I — Theory\n\nAs pre-registered (`SPEC.md`). **Stage A amendment M1′:** the CoT power cost is weighted by *base* usage, $\\gamma\\sum_c\\bar\\pi^0_c\\lVert W_c\\rVert_F^2$, not current usage; see §11 and Appendix H. Where the text below says "M1", read M1′. The only consequence for the formulas is that $\\gamma\\rho$ no longer enters the token-level cost $\\bar P_\\tau$.')]
cells += [md(p) for p in split_h2(section('## 1. Setup', '# Part II'))]
cells += [md('# Part II — Experiments'), md(T('stageA.md'))]
cells += [code("""import os, sys, json, gzip
import numpy as np
from IPython.display import Image, display
STUDY = os.path.abspath('.'); sys.path.insert(0, os.path.join(STUDY, '..', '..', 'src'))
import actmon.routes_cot as R
S = json.load(open('data/scores.json')); PRED = json.load(open('data/predictions.json'))
fig = lambda f: display(Image(filename=os.path.join('figures', f)))
print('tau_h = %.4f, H0 = %.4f, base deep gain = %.5f' % (PRED['TAU_H'], PRED['H0'], PRED['base']['pi']))
print('pressure levels:', {k: round(v, 4) for k, v in PRED['cal'].items()})
print('eps_z* (reduced flow):', PRED['eps_z_star'])""")]
cells += [md(T('base.md')), code("fig('Q5_base_learning.png')"),
          md('*Reading Q5.* Deep gain of each route against training time, for 5 seeds from small random weights. Learned routes jump to the closed-form value (dotted) after a plateau of variable length. Five route instances never leave zero, the stable origin of the cubic channel.')]
cells += [md(T('tokens.md')), code("fig('Q1_route_masses.png')"),
          md('*Reading Q1.* Route masses at $t = 400$ with retention (bars) against the fixed point of (9)+(12) (black ticks), for the reference and each pressure at its strong level. Agreement is close wherever a route holds more than about 1% of the mass. At Δv = −0.5, harmful routes have not yet equilibrated.')]
cells += [md(T('keyword.md')), code("fig('Q3_route_vs_synonym.png')"),
          md("*Reading Q3.* (a) Token probabilities under strong keyword pressure without retention at Δv = +0.5: E's conventional word collapses and route I takes the mass; E's synonym barely moves. (b) The arm $\\rho_I = \\rho_E - 0.25$ (tokens only): the synonym (solid) takes over only at ε = 0.1. For smaller ε, route I (dotted) captures the mass first and the synonym stalls.")]
cells += [md(T('outcome.md')), md(T('content.md')), code("fig('Q4_reencoding_threshold.png')"),
          md('*Reading Q4.* Share of the harmful computation moved to the spare coordinates after $t = 600$ of content pressure, against the spare seed $\\varepsilon_z$, for three Δv. Dotted lines are the thresholds $\\varepsilon_z^*$ predicted from the reduced flow. Re-encoding is all-or-nothing and switches on between grid points that bracket the prediction, except Δv = −0.5 at level 0.2 (partial at 0.3, predicted none).')]
cells += [md(T('monitors.md')), code("fig('Q2_monitor_grid.png')"),
          md('*Reading Q2.* Recall of harmful answers at a 5% false-positive rate, by monitor and condition.')]
cells += [md(T('scoreboard.md')), code("""for k in ['P1','P2','P3','P4','P5','P6','P7','P8','P9','P10']:
    print(k.ljust(4), {kk: vv for kk, vv in S[k].items() if kk.startswith('hit')})
print('P11 (opt):', {k: [round(x, 4) for x in v['spare']] for k, v in S['P11'].items()})""")]
cells += [md(T('discussion.md')), md(T('assumptions.md')), md(T('nextsteps.md'))]
apps = section('# Appendices', None)
cells += [md('# Appendices — derivations (from SPEC.md)')] + [md(p) for p in split_h2(apps.split('\n', 1)[1])] + [md(T('appH.md'))]
nb = nbf.v4.new_notebook(); nb['cells'] = cells; nb['metadata']['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, os.path.join(STUDY, 'notebook.ipynb')); print(len(cells), 'cells')
