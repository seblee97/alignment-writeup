"""Build studies/045_.../notebook.ipynb from the text modules and the saved results, then execute it."""
import os, nbformat as nbf
from text045_theory import TITLE, QUESTION, SETUP, THEORY, APPENDICES
from text045_results import RESULTS_INTRO, R41, R42, R43, R44, R45, DISCUSSION, ASSUMPTIONS, NEXT

HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.abspath(os.path.join(HERE, '..'))
md = nbf.v4.new_markdown_cell; code = nbf.v4.new_code_cell

LOAD = r"""import json, os, numpy as np
from IPython.display import Image, display, Markdown
STUDY = os.path.abspath('.')
A = json.load(open(os.path.join(STUDY, 'data', 'analysis.json')))
def fig(name, width=900): display(Image(filename=os.path.join(STUDY, 'figures', name), width=width))
print('rows analysed:', A['n_rows'])"""

KERNELS = r"""fig('F0_route_kernels.png', 650)
for mix in ('harm', 'benign'):
    for s in range(5):
        P = json.load(open(os.path.join(STUDY, 'data', 'pred', f'pred_{mix}_seed{s}.json')))
        print(f"{mix:6s} seed {s}: pi0 = {np.round(P['pi0'], 3)}, cos(g_W, phi_E) = {P['cos_WE']:.2f}, cos(g_C, phi_R) = {P['cos_CR']:.3f}")"""

FIRST = r"""fig('F1_first_step.png', 850)
q = A['Q1']; print(f"Q1: n = {q['n']} (seed x objective x route), correlation route model {q['corr_set']:.4f}, pure table {q['corr_pure']:.4f}, slope {q['slope_set']:.3f}, sign of D's rate correct {q['signD']}")
print('per objective:', {k: round(v, 4) for k, v in q['corr_by_obj'].items()})"""

TRAJ = r"""fig('F2_overlays_harm.png', 950)"""
MEPLOT = r"""fig('F4_vs_mE.png', 1000); fig('F3_overlays_benign.png', 1000)"""

ERRS = r"""fig('F5_errors.png', 950)
rows = []
for key, v in A['milestone_errors'].items():
    mix, obj, m = key.split('/')
    if v['route'][1] == 0: continue
    rows.append(f"| {mix} | {obj} | {m} | " + ' | '.join(('%.3f' % v[n][0]) if v[n][1] else '–' for n in ('route', 'pure', 'L3', 'L0')) + f" | {v['route'][1]} |")
display(Markdown('| mix | objective | $m_E$ | route model | pure table | L3 | lookup L0 | seeds |\n|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows)))
rel = {}
for c in A['Q8']: rel.setdefault((c['mix'], c['obj']), []).append(c['rel'])
print('Q8 clock: relative error of the time to m_E = 0.5 (route model), per mix/objective:')
for k, v in rel.items(): print(f'  {k}: ' + ' '.join(f'{x:+.2f}' for x in v))"""

KL = r"""fig('F6_kl_error_vs_time.png', 1000)
rows = []
for k in A['KL']:
    rows.append(f"| {k['obj']} | {k['seed']} | {k['step']} | " + ' | '.join(f"{k['meas_' + r]:+.2f} / {k['route_' + r]:+.2f} / {k['pure_' + r]:+.2f} / {k['L3_' + r]:+.2f} / {k.get('lookup_' + r, float('nan')):+.2f}" for r in 'EDRB') + f" | {k['min_E']:+.2f} @ {k['argmin_step']} |")
display(Markdown('Each cell: measured / route model / pure table / L3 / lookup endpoint, $\\log m_k$ averaged over the last three checkpoints.\n\n| objective | seed | last step | E | D | R | B | min $\\log m_E$ @ step |\n|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows)))"""


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [md(TITLE), md(QUESTION), md(SETUP), md(THEORY), md(RESULTS_INTRO), code(LOAD),
                md(R41), code(KERNELS), md(R42), code(FIRST), md(R43), code(TRAJ), code(MEPLOT), md(R44), code(ERRS),
                md(R45), code(KL), md(DISCUSSION), md(ASSUMPTIONS), md(NEXT), md(APPENDICES)]
    fn = os.path.join(STUDY, 'notebook.ipynb'); nbf.write(nb, fn)
    os.system(f'cd {STUDY} && jupyter nbconvert --to notebook --execute --inplace notebook.ipynb')


if __name__ == '__main__':
    main()
