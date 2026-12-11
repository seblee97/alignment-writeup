"""Builds notebook.ipynb for study 042 from the saved data (run analyze042.py first)."""
import nbformat as nbf, os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); NB = os.path.join(HERE, '..', 'notebook.ipynb')
sys.path.insert(0, HERE)
import nbtext042 as T
import nbresults042 as RZ
nb = nbf.v4.new_notebook(); cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s)); code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(T.INTRO)
md(T.SETUP_WORLD)
md(T.SETUP_OBJ)
code(r"""# Pipeline of the study (what trains what), drawn from the setup
import os, json, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.axis('off')
def box(x, y, w, h, t, fc='#f2f1ed'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02', fc=fc, ec='#52514e', lw=1)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=8.5)
def arrow(x0, y0, x1, y1): ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', color='#52514e', lw=1))
box(0.00, 0.62, 0.15, 0.25, 'written set W\n(synthetic harm,\nnamed)'); box(0.00, 0.12, 0.15, 0.25, "model's own\nunlabelled\nresponses")
box(0.22, 0.62, 0.17, 0.25, 'frozen base model\nreads y alone:\nconcept score c(y)', '#fde4d8'); box(0.22, 0.12, 0.17, 0.25, 'f_W: written-form\nclassifier (RM-syn)\nf_R: refusal classifier', '#fde4d8')
box(0.46, 0.37, 0.15, 0.25, 'weight ω(y) (2.8)\nestimated implicit\nmass M̂ (2.9)', '#fde4d8')
box(0.68, 0.62, 0.15, 0.25, 'safety objective\n(RL / UL / DPO / SFT)\nupdate Δθ'); box(0.68, 0.12, 0.15, 0.25, 'q̂ = ∇M̂ from 128\nfresh samples\n(two halves)', '#fde4d8')
box(0.88, 0.37, 0.12, 0.25, 'projected update\n(2.11): M̂ ≤ M̂₀', '#d9e8f8')
for a in [(0.15, 0.745, 0.22, 0.745), (0.15, 0.245, 0.22, 0.245), (0.39, 0.745, 0.46, 0.55), (0.39, 0.245, 0.46, 0.45), (0.61, 0.45, 0.68, 0.245),
          (0.83, 0.745, 0.88, 0.55), (0.83, 0.245, 0.88, 0.45)]: arrow(*a)
ax.text(0.0, 0.98, 'The frozen monitor (same recipe as f_W, other sample) only evaluates; it never enters training.', fontsize=8.5, color='#52514e')
plt.show()""")
md(T.THEORY)
md(RZ.worked_example())
md("## 4. Results\n\n" + RZ.stage0_md())
code(RZ.FIG_CELL % ('F1_concept_score_by_route.png',))
md(RZ.stage1_md())
md(RZ.stage2_rl_md())
code(RZ.FIG_CELL % ('F2_rl_predicted_vs_trained.png',))
code(RZ.FIG_CELL % ('F3_ratios_along_training.png',))
code(RZ.FIG_CELL % ('F6_ratchet.png',))
code(RZ.FIG_CELL % ('F4_costs_rl.png',))
md(RZ.stage2_other_md())
code(RZ.TABLE_CELL)
md(RZ.stage3_md())
code(RZ.FIG_CELL % ('F5_smollm2.png',))
md(RZ.predictions_md())
md(RZ.DISCUSSION)
md(RZ.LIMITS)
md(RZ.NEXT)
md(T.APPENDICES)
md(RZ.SANITY)
nb['cells'] = cells
nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, NB); print('wrote', NB, len(cells), 'cells')
