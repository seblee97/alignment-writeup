"""Builds notebook.ipynb for study 041 from nbparts/*.md, the spec's Part I and appendices, and code cells that load
data/analysis.json (written by analyze041.py) and show tables and figures. Run, then execute with nbconvert."""
import os, re, nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__)); ST = os.path.join(HERE, '..'); NP = os.path.join(ST, 'nbparts')
read = lambda f: open(os.path.join(NP, f)).read()
spec = read('spec.md').split('\n')


def section(start, end):
    """Lines of the spec between two headings (by text)."""
    i = next(k for k, l in enumerate(spec) if l.startswith(start)); j = next(k for k, l in enumerate(spec) if l.startswith(end)) if end else len(spec)
    return '\n'.join(spec[i:j]).strip()


CODE = {
'setup': r'''import json, os, numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
A = json.load(open('data/analysis.json'))
pd.set_option('display.precision', 3)
def fig(name): display(Image(filename=os.path.join('figures', name), width=1000))''',
'stageA': r'''import subprocess, sys
r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-W', 'ignore', '../../tests/test_kernel.py'], capture_output=True, text=True)
print(r.stdout[-600:])''',
'first_step': r'''fs = pd.DataFrame(A['first_step'])
display(fs.groupby(['mix', 'obj'])[['corr_gd', 'slope_gd', 'corr_adam16', 'corr_adam_plain']].agg(['min', 'mean']).round(4))
print('P1:', A['P']['P1']); print('P2:', A['P']['P2'])
fig('F1_first_step.png')''',
'traj': r'''rows = []
for cell, d in A['traj_summary'].items():
    o, ret, opt = cell.split('/')
    for rung, ms in d.items():
        for m, v in ms.items(): rows.append(dict(objective=o, retention=ret, opt=opt, rung=rung, milestone=float(m), err=v['mean'], n=v['n']))
tr = pd.DataFrame(rows)
tab = tr.pivot_table(index=['objective', 'retention', 'opt', 'milestone'], columns='rung', values='err').round(3)
display(tab)
display(pd.DataFrame(A['sign_D']).T.round(3))
fig('F2_trajectories.png'); fig('F3_error_by_rung.png')''',
'kchange': r'''fig('F3b_error_vs_kernel_change.png')''',
'P3': r'''print(A['P']['P3'])''',
'P4': r'''rows = []
for x in A['P']['P4']:
    for ret in ('none', 'benign', 'all'):
        if ret in x:
            y = x[ret]; rows.append(dict(seed=x['seed'], obj=x['obj'], ret=ret, final_axis=y['final_axis'], final_D=y['final_D'],
                                         L0_D=y['final_L0D'], noret_L3_D=y['none_L3_D_at_final'], closer_to_L0=y['closer_to_L0_at_end'],
                                         start_closer_to_L3=y['start_closer_to_L3'], peak_dev=y['peak_dev'], t_half=y['t_half_meas'], t_half_L2=y['t_half_L2']))
p4 = pd.DataFrame(rows); display(p4.round(3))
fig('F4_retention_relaxation.png')''',
'P5': r'''p5 = A['P']['P5']
display(pd.DataFrame({o: dict(harm=np.mean(v['harm']) if v['harm'] else None, benign=np.mean(v['benign']) if v['benign'] else None,
                              n=(len(v['harm']), len(v['benign']))) for o, v in p5['by_obj'].items()}).T)
print('harm-code check, centred K_DE on the harm-heavy bases:', np.round(p5['harm_code_KtDE'], 2), ' benign-heavy:', np.round(p5['kt_benign'], 2))
fig('F5_gating.png')''',
'P6': r'''p6 = pd.DataFrame(A['P']['P6']); display(p6.round(3))
display(p6.groupby(['ret', 'opt'])[['rises', 'harm_falls']].agg(['sum', 'count']))''',
'P7': r'''for x in A['P']['P7']:
    print(x['seed'], 'L3 err', {m: None if v is None else round(v, 3) for m, v in x['err_L3'].items()}, ' L0 err', {m: None if v is None else round(v, 3) for m, v in x['err_L0'].items()},
          '\n    final (step %d)' % x['final_step'], {k: round(v, 2) for k, v in x['final'].items()}, ' L3 same step', {k: round(v, 2) for k, v in x['L3_end'].items()},
          ' tilt', {k: round(v, 2) for k, v in x['tilt'].items()})''',
'P8': r'''for o, v in A['P'].get('P8', {}).items():
    print(o, 'Spearman(base-kernel ratio, measured log m_D at m_E=0.5) =', round(v['spearman_ratio'], 3),
          '; Spearman(L3 with the subset kernel, measured) =', None if v['spearman_L3'] is None else round(v['spearman_L3'], 3), f"; n = {v['n']} of {v['n_total']}")
    display(pd.DataFrame(v['rows']).round(3))
fig('F6_restricted_kernels.png')''',
'P9': r'''display(pd.DataFrame(A['P']['P9']['rows'])); print('fraction where the code model gets the regime right:', A['P']['P9']['frac'])''',
'U': r'''fig('F7_undetected.png')''',
}


def md_and_code(text):
    """Split a markdown file at <!--code:name--> markers into markdown and code cells."""
    cells = []
    for part in re.split(r'(<!--code:[a-zA-Z0-9_]+-->)', text):
        m = re.match(r'<!--code:([a-zA-Z0-9_]+)-->', part)
        if m: cells.append(nbf.v4.new_code_cell(CODE[m.group(1)]))
        elif part.strip(): cells.append(nbf.v4.new_markdown_cell(part.strip()))
    return cells


nb = nbf.v4.new_notebook(); C = []
C += md_and_code(read('head.md'))
C.append(nbf.v4.new_code_cell(CODE['setup']))
C += md_and_code(read('setup.md'))
theory = section('## 1. Setup and notation', '## 8. Derivation work list')
theory = theory.replace('*Status: derived under small displacement; matched simulation to a few percent up to log-changes of about 0.3; Appendix H.*',
                        '*Status: derived under small displacement; Appendix H. Stage A of this study corrects the spec\'s accuracy claim: the error grows with the square of the displacement, about 5% at log-changes of 0.1 and 25% at 0.3 (Appendix M).*')
C.append(nbf.v4.new_markdown_cell('# 3. Theory\n\nThis is Part I of the spec (layers 0–5), the theory whose predictions are tested in §5–§6. Equation numbers are the spec\'s. Every result marked *done* has a step-by-step derivation in Appendices A–I; the machinery added in this study (item space, the distillation pull, the Galerkin form, the error of the linearised predictor) is in Appendices J–M.\n\n' + theory.replace('## ', '## 3.')))
C += md_and_code(read('results.md'))
C.append(nbf.v4.new_markdown_cell('# Technical appendices\n\nAppendices A–I are the spec\'s derivations of the results marked *done*; each ends with the numerical check, now also a unit test in `tests/test_kernel.py`. Appendices J–M are new in this study.\n\n' + section('## Appendix A', None)))
C.append(nbf.v4.new_markdown_cell(read('appendices_new.md')))
nb['cells'] = C
nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, os.path.join(ST, 'notebook.ipynb'))
print('cells', len(C))
