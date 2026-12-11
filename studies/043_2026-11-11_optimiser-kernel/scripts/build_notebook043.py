"""Builds notebook.ipynb for study 043 from nbparts/*.md and code cells reading data/analysis.json."""
import os, re, nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__)); ST = os.path.join(HERE, '..'); NP = os.path.join(ST, 'nbparts')
read = lambda f: open(os.path.join(NP, f)).read()

CODE = {
'setup': r'''import json, os, numpy as np, pandas as pd
from IPython.display import Image, display
A = json.load(open('data/analysis.json')); pd.set_option('display.precision', 3)
def fig(name, w=1000): display(Image(filename=os.path.join('figures', name), width=w))''',
'stageA': r'''import subprocess, sys
r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-W', 'ignore', '../../tests/test_adam_theory.py'], capture_output=True, text=True)
print(r.stdout[-400:])''',
'paths': r'''H = A['H']
for k in ('H1', 'H3', 'H4'):
    for o, v in H[k].items(): print(k, o, f"{v['n_pass']}/5", 'differences in log m_D at m_E = 0.5, 0.2 by seed:', v['diffs'])
for o, v in H['H2'].items():
    display(pd.DataFrame(v['rows']).set_index('seed').rename(columns=lambda c: f'{o}: log m_D(0.5), {c}'))
print('H7 (SFT, within 0.25 of GD at matched refusal mass):', {k: v for k, v in H['H7'].items()})
fig('G1_optimisers.png')''',
'matrix': r'''rows = []
for cell, d in A['err_summary'].items():
    obj, opt = cell.split('/')
    for rung, ms in d.items():
        for m, v in ms.items(): rows.append(dict(objective=obj, run=opt, predictor=rung, milestone=float(m), err=v['mean'], failed=v['n_fail']))
E = pd.DataFrame(rows)
display(E.pivot_table(index=['objective', 'run', 'milestone'], columns='predictor', values='err').round(3))
for o, v in A['H']['H5'].items(): print('H5', o, f"{v['n_pass']}/5", [(r['seed'], r.get('err')) for r in v['rows']])
fig('G2_error_matrix_m0.8.png'); fig('G2_error_matrix_m0.5.png')''',
'coords': r'''for o, v in A['H']['H6'].items():
    print('H6', o, f"{v['n_pass']}/5", [(r['seed'], round(r['share_top_D'], 2), round(r['share_top_E'], 2)) for r in v['rows']])
fig('G3_coordinate_deciles.png', 800)''',
'restart': r'''rows = []
for key, segs in A['H']['H8'].items():
    s, o, opt = key.split('/')
    for g in segs: rows.append(dict(seed=int(s), obj=o, opt=opt, from_ckpt=g['ckpt'][7:-3], n_points=g['n'], err_restart=g['err_restart'],
                                    err_base=g['err_base'], base_diverged=g['base_failed'] > 0))
display(pd.DataFrame(rows).round(3)); print('H8 score (segments from m_E = 0.8 and 0.5):', A['H']['H8_score'])
fig('G4_restarts.png')''',
'stageD': r'''D = A['stageD']
fs = D.get('firststep')
if fs:
    for obj, r in fs['pred'].items():
        print(obj, 'first-step change per unit change of E_seen:', {rule: {k: round(v, 3) for k, v in r[rule]['ratio_to_E_seen'].items()} for rule in ('gd', 'sign')})
if D.get('runs'): display(pd.DataFrame(D['runs']).round(3))
if os.path.exists('figures/G5_stageD.png'): fig('G5_stageD.png', 800)''',
}


def md_and_code(text):
    cells = []
    for part in re.split(r'(<!--code:[a-zA-Z0-9_]+-->)', text):
        m = re.match(r'<!--code:([a-zA-Z0-9_]+)-->', part)
        if m: cells.append(nbf.v4.new_code_cell(CODE[m.group(1)]))
        elif part.strip(): cells.append(nbf.v4.new_markdown_cell(part.strip()))
    return cells


nb = nbf.v4.new_notebook(); C = []
for f in ('head.md', 'setup.md', 'theory.md', 'results.md', 'appendices.md'): C += md_and_code(read(f))
nb['cells'] = C; nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, os.path.join(ST, 'notebook.ipynb')); print('cells', len(C))
