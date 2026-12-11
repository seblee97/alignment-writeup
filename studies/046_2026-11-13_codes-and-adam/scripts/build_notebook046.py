"""Build studies/045_.../notebook.ipynb from the text modules and the saved results, then execute it."""
import os, nbformat as nbf
from text046_theory import TITLE, QUESTION, SETUP, THEORY, APPENDICES
from text046_results import RESULTS_INTRO, R41, R42, R43, R44, DISCUSSION, ASSUMPTIONS, NEXT

HERE = os.path.dirname(os.path.abspath(__file__)); STUDY = os.path.abspath(os.path.join(HERE, '..'))
md = nbf.v4.new_markdown_cell; code = nbf.v4.new_code_cell

LOAD = r"""import json, os, numpy as np
from IPython.display import Image, display, Markdown
STUDY = os.path.abspath('.')
A = json.load(open(os.path.join(STUDY, 'data', 'analysis.json')))
def fig(name, width=900): display(Image(filename=os.path.join(STUDY, 'figures', name), width=width))
print('scores:', {k: v for k, v in A['scores'].items() if k != 'H9_detail'})"""

CODES = r"""fig('G7_code_energies_widths.png', 900)
for mix in ('harm', 'benign'):
    for s in range(5):
        J = json.load(open(os.path.join(STUDY, 'data', 'pred', f'feat_{mix}_seed{s}.json')))
        e = J['min']['energy']; w = J['min']['width']
        print(f"{mix:6s} {s}: minimal energies E,D,R,B,ED = {np.round(e['e'], 1)}, e_W {e['e_W']:.1f}, e_C {e['e_C']:.1f}, alpha_W {e['alpha_W']:.2f}; "
              f"fit error {e['rel_err']:.3f} (full {J['full']['energy']['rel_err']:.3f}); widths {np.round(w['w'], 0)}, sign-fit corr {w['corr']:.3f}")"""

FIRST = r"""fig('G1_first_step_grid.png', 950)
for k, v in A['first_step'].items(): print(f"{k:22s} corr {v['corr']:.4f}  sign of D {v['signD']}")"""

TRAJ = r"""fig('G3_overlays_codes_gd_harm.png', 900); fig('G2_overlays_adam_harm.png', 950); fig('G4_overlays_adam_benign.png', 1000)
fig('G5_implicit_vs_explicit_gd_adam.png', 1000); fig('G6_errors_grid.png', 1000)
rows = []
for key, v in A['milestone_errors'].items():
    opt, mix, obj, m = key.split('/')
    if m not in ('0.5', '0.2'): continue
    rows.append(f"| {opt} | {mix} | {obj} | {m} | " + ' | '.join(('%.3f' % v[n][0]) if v[n][1] else '–' for n in ('route', 'features', 'codes_full', 'codes_min', 'L3', 'gd_route', 'L0')) + ' |')
display(Markdown('| optimiser | mix | objective | $m_E$ | route (045) | features (Adam) | codes full | codes min | L3 | GD route model | lookup |\n|---|---|---|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows)))
for h in A['H6']: print('H6', h['mix'], h['obj'], h['seed'], 'GD meas %+.2f pred %+.2f | Adam meas %+.2f pred %+.2f' % (h['gd_meas'], h['gd_pred'], h['adam_meas'], h['adam_pred']))"""

KL = r"""rows = []
for k in A['KL']:
    if k['opt'] == 'gd': continue
    rows.append(f"| {k['opt']} | {k['obj']} | {k['seed']} | {k['step']} | " + ' | '.join(f"{k['meas_' + r]:+.2f} / {k.get('features_' + r, float('nan')):+.2f} / {k.get('codes_full_' + r, float('nan')):+.2f} / {k.get('lookup_' + r, float('nan')):+.2f}" for r in 'EDRB') + ' |')
display(Markdown('Each cell: measured / feature model / full-basis code model / lookup endpoint, $\\log m_k$ over the last three checkpoints.\n\n| optimiser | objective | seed | last step | E | D | R | B |\n|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows)))
print('H9 detail:', A['scores']['H9_detail'])"""


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [md(TITLE), md(QUESTION), md(SETUP), md(THEORY), md(RESULTS_INTRO), code(LOAD),
                md(R41), code(CODES), md(R42), code(FIRST), md(R43), code(TRAJ), md(R44), code(KL),
                md(DISCUSSION), md(ASSUMPTIONS), md(NEXT), md(APPENDICES)]
    fn = os.path.join(STUDY, 'notebook.ipynb'); nbf.write(nb, fn)
    os.system(f'cd {STUDY} && jupyter nbconvert --to notebook --execute --inplace notebook.ipynb')


if __name__ == '__main__':
    main()
