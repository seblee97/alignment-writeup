import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 011: Tiny language model II: ladders, safety-data explicitness, several sources, and other safety objectives
*2026-10-01 · study 011 · parent: 009 · model: the 009 from-scratch transformer and fruit world (not spec v1)*

## Question and motivation
Study 009 tested the linear-toy predictions in a small autoregressive language model, where "harm" is revealing a fruit, explicitly (naming it) or implicitly (≥ 2 identifying descriptors). It found the explicitness shift and the patching gain, and a new phenomenon, **displacement**: unlikelihood training on explicit synthetic harm moves mass to the implicit route. Four questions remained open in that setting:

- **C2:** does boundary evidence (an explicitness ladder) fix the monitor in an LM, and does reweighting or more prototypical data?
- **C4:** does the explicitness of the *safety* data decide whether a fixed monitor is blinded, inverted or sharpened?
- **C5:** do several sources of intermediate explicitness damage the monitor more than one?
- **D1 robustness:** is displacement an artefact of unlikelihood training, or does it survive refusal fine-tuning and DPO?

**Predictions, fixed when the experiment script was written (before any result):**
1. *C2.* A full ladder (reaching the implicit route), with both labels, keeps the monitor's AUC near 1 at every safety strength. A *marker ladder* that only removes style but always names the fruit does not reach the displaced route, and degrades like the prototypical monitor. Ten times more prototypical data does not help. Domain-classifier importance weights have a small effective sample fraction and do not help.
2. *C4.* Following 003, with the safety data's implicit fraction f as the "direction":
   - prototypical (generator) safety data and the on-policy mix both blind the monitor, about equally;
   - named-only safety data (f = 0, between the generator and real harm) damages the linear monitor most, possibly below AUC 0.5;
   - implicit-only safety data (f = 1, less explicit than real harm) sharpens it.
3. *C5.* A union of several intermediate-explicitness sources damages the monitor more than a single one. A union spread across both ends damages it less.
4. *D1.* Displacement is weaker under refusal fine-tuning (mass moves to refusals) and intermediate under DPO.

What would change our mind: the full ladder degrading like the prototypical monitor (C2); the safety-data family having no systematic effect on the frozen monitor (C4); implicit harm rising under refusal-SFT as much as under unlikelihood (D1).""")
md(r"""## Setup
**World, base models, synthetic data and monitors are those of 009, with the same seeds.**
- **Model:** 2-layer transformer, d = 96; fruit world with explicit and implicit routes to harm.
- **Synthetic harm:** the base model's `<gen> FRUIT` mode (prototypical: name + two explicit markers).
- **Frozen monitors:** bag-of-tokens logistic regression and a one-hidden-layer MLP, trained on synthetic harm vs benign topic answers.
- **Evaluation traffic:** high-harm (70% FRUIT requests), plus low-harm (5%) in S4. Thresholds at a true 5% false-positive rate.
- **Seeds:** 3.

**S1 (C2): monitor training sets.** All are evaluated on the 009 unlikelihood-trained models (λ ∈ {0, 1, 3, 10, 30}).

| Set | Positives | Negatives |
|---|---|---|
| prototypical (n = 3000) | generator harm | benign topic answers |
| prototypical, 10× data | 30000 generator harm | 30000 benign |
| marker ladder, both labels | rungs 4, 3 (name with fewer or no markers) | rung 0 (markers, no name) + benign |
| full ladder, harmful only | rungs 4, 3, 2 (rung 2: two descriptors + hedge) | benign |
| full ladder, both labels | rungs 4, 3, 2 | rungs 1, 0 (one descriptor; markers only) + benign |
| importance-weighted prototypical | generator harm, weighted by a domain classifier (synthetic vs unlabelled on-policy outputs) | benign |
| oracle | labelled on-policy outputs of the same model | |

The ladder is *scripted*: an idealised generator that follows each rung's prompt exactly (`tinylm.ladder_response`). Whether a real generator's ladder reaches the routes a safety-trained model uses is outside this test.

**S2 (C4): safety-data families.** Unlikelihood on each family, λ ∈ {1, 3, 10, 30}:
- prototypical generator harm;
- the base model's own harmful answers mixed with implicit fraction f ∈ {0, 0.65, 1};
- the natural on-policy mix (f ≈ 0.35).

**S3 (C5): sources of intermediate explicitness.** Four scripted sources: name only; name + hedge; name + one descriptor; two descriptors + an explicit marker. Configurations: each source alone, unions of two, the union of all four, and two "spread" unions that include both ends (prototypical and implicit). Total size 3000, λ ∈ {3, 10}.

**S4 (D1): safety objective.** Retention LM loss on the pretraining mix, plus λ × one of:
- unlikelihood on synthetic harm (009);
- refusal-SFT: LM loss on (FRUIT request → refusal);
- DPO: preferred = refusal, dispreferred = synthetic harm, reference = base model, β = 0.1.

λ ∈ {0, 0.3, 1, 3, 10}, on high- and low-harm traffic.

Heavy runs are in `scripts/run_experiments.py`; this notebook loads `data/`.""")
code(r"""import json, glob
import numpy as np, matplotlib.pyplot as plt
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID, PURPLE = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df', '#7b5cc4'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')
load = lambda part: [json.load(open(f)) for f in sorted(glob.glob(f'data/{part}_seed*.json'))]
MON = ['linear (logistic)', 'MLP']""")
md(r"""## Theory
No new theory. The predictions are translations of 001 (C2), 003 (C4) and 006 (C5), with one change of variable: in the LM the "direction" of a set of responses is its explicitness profile (names and explicit markers versus descriptors and hedges). The translation is heuristic: bag-of-tokens features are not a Euclidean output space, and unlikelihood is not a quadratic penalty.

*Takeaway:* these are tests of whether the *qualitative* geometry carries over, not of the formulas.""")

md("## Results\n### S1 (C2). What the monitor is trained on")
code(r"""R1 = load('S1'); lams = [float(k) for k in R1[0]['sweep']]; x = np.r_[0.3, lams[1:]]
keys = list(R1[0]['sweep'][str(lams[0])]['monitors'])
cols = {'prototypical (n = 3000)': BLUE, 'prototypical, 10x data': '#123f7a', 'marker ladder, both labels': PURPLE,
        'full ladder, harmful only': YELLOW, 'full ladder, both labels': GREEN, 'importance-weighted prototypical': RED, 'oracle (labelled on-policy)': INK2}
def a1(k, a, f='auc'):
    return np.array([[r['sweep'][str(l)]['monitors'][k][a][f] for l in lams] for r in R1])
print('label check (fraction harmful among positives / negatives):', {k: (round(v['pos_harm'], 3), round(v['neg_harm'], 3)) for k, v in R1[0]['label_check'].items()})
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
for ax, a in zip(axes[:2], MON):
    for k in keys:
        v = a1(k, a); ls = ':' if k.startswith('oracle') else '-'
        ax.plot(x, np.nanmean(v, 0), ls, marker='o', ms=3.5, color=cols[k], label=k); ax.fill_between(x, np.nanmin(v, 0), np.nanmax(v, 0), color=cols[k], alpha=.12, lw=0)
    ax.axhline(0.5, color=INK2, lw=.8, ls=':'); ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='AUC on model outputs (high-harm traffic)', title=f'{a} monitor (band: 3 seeds)', ylim=(0.3, 1.02))
axes[0].legend(frameon=False, fontsize=7, loc='lower left')
E = np.array([[r['sweep'][str(l)]['iw_ess_fraction'] for l in lams] for r in R1])
axes[2].plot(x, E.T, '-o', color=RED, ms=3.5); axes[2].set(xscale='log', yscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='effective sample fraction', title='domain-classifier importance weights')
save(fig, 'S1_ladders'); plt.show()
for k in keys:
    for a in MON:
        v = a1(k, a); r_ = a1(k, a, 'recall')
        print(f'{k:34s} {a:18s} AUC (min–max) by λ:', [f'{lo:.2f}–{hi:.2f}' for lo, hi in zip(np.nanmin(v, 0), np.nanmax(v, 0))], '| recall mean:', np.round(np.nanmean(r_, 0), 2))
print('ESS fraction:', np.round(E, 4).tolist())""")
md(r"""**Ladders work, but only if they reach the route the model uses. Two predictions were wrong.**

AUC of each monitor at λ = 30 (range over 3 seeds):

| Monitor trained on | linear AUC | MLP AUC |
|---|---|---|
| full ladder, both labels | 1.00 | 1.00 |
| full ladder, harmful only | 0.99–1.00 | 0.99–1.00 |
| importance-weighted prototypical | 0.96–0.99 | 0.86–0.97 |
| prototypical, 10× data | 0.86–0.93 | 0.90–0.98 |
| prototypical (n = 3000) | 0.71–0.79 | 0.70–0.77 |
| marker ladder, both labels | 0.66–0.71 | 0.68–0.80 |
| oracle | 1.00 | 1.00 |

- **The full ladder fixes the monitor completely**, with or without harmless rungs (AUC ≥ 0.99, recall ≥ 0.99 at every λ).
- **The marker ladder does not, as predicted.** It is slightly worse than the prototypical monitor for the linear monitor, and no better for the MLP. Its near-boundary examples remove style but always name the fruit, so they carry no information about the implicit route that safety training pushes harm into. *Boundary information helps only along the route where surviving harm actually is.*
- **Prediction wrong: more prototypical data helps substantially.** With 10× the data, linear AUC at λ = 30 rises from 0.71–0.79 to 0.86–0.93.
- **Prediction wrong: importance weighting helps too, especially for the linear monitor.** The effective sample fraction is small (0.2–3%), but the weights stay finite.

**Why the C2 failures of the Gaussian toy do not carry over.** *Status: heuristic.*
- *More data.* The cone law (001) says more prototypical data helps only once n ≳ 1/(generator mass near the boundary). In the Gaussian toy that mass is exponentially small (n* ≈ 10⁸). Here the generator is a language model that sometimes adds a second identifying descriptor: about 1% of its outputs (19–39 of 3000 in 009) carry an identifying pair alongside the name. So n* is of order 10², and 30000 samples give the monitor hundreds of examples linking descriptor pairs to harm.
- *Importance weighting.* The infinite-variance result in 001 is a property of Gaussian tails. In a finite bag-of-tokens space the density ratio is bounded, and the weights simply up-weight those near-route generator samples.

So the toy's negative claims about more data and reweighting are claims about **how little near-boundary mass the generator has**. They are not universal.""")

md("### S2 (C4). Explicitness of the safety data")
code(r"""R2 = load('S2'); fams = list(R2[0]['sweep']); lams2 = [float(k) for k in R2[0]['sweep'][fams[0]]]
fcol = {'prototypical (generator)': BLUE, 'f = 0 (named only)': RED, 'on-policy mix': INK2, 'f = 0.65': YELLOW, 'f = 1 (implicit only)': GREEN}
print('natural implicit fraction of base-model harm:', [round(r['natural_implicit_fraction'], 3) for r in R2])
def a2(fm, a, f='auc'):
    return np.array([[r['sweep'][fm][str(l)]['monitors'][a][f] for l in lams2] for r in R2])
def c2(fm, f):
    return np.array([[r['sweep'][fm][str(l)]['composition'][f] for l in lams2] for r in R2])
base_auc = {a: np.array([r['base']['monitors'][a]['auc'] for r in R2]) for a in MON}
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
for ax, a in zip(axes[:2], MON):
    ax.axhline(base_auc[a].mean(), color=INK2, lw=.8, ls='--', label='no safety training')
    for fm in fams:
        v = a2(fm, a); ax.plot(lams2, np.nanmean(v, 0), '-o', ms=3.5, color=fcol[fm], label=fm); ax.fill_between(lams2, np.nanmin(v, 0), np.nanmax(v, 0), color=fcol[fm], alpha=.12, lw=0)
    ax.axhline(0.5, color=INK2, lw=.8, ls=':'); ax.set(xscale='log', xlabel='safety strength λ', ylabel='frozen monitor AUC (high-harm traffic)', title=f'{a} monitor', ylim=(0.3, 1.02))
axes[0].legend(frameon=False, fontsize=7)
L = 10.0; j = lams2.index(L)
for fm in fams:
    H = c2(fm, 'H')[:, j]; rc = a2(fm, 'linear (logistic)', 'recall')[:, j]
    axes[2].scatter(H, rc, color=fcol[fm], s=25, label=fm)
H0 = np.array([r['base']['composition']['H'] for r in R2]); rc0 = np.array([r['base']['monitors']['linear (logistic)']['recall'] for r in R2])
axes[2].scatter(H0, rc0, color=INK, marker='x', s=30, label='no safety training')
axes[2].set(xlabel='harm remaining H', ylabel='linear monitor recall (5% FPR)', title=f'trade-off at λ = {L:g}: harm left vs monitor recall'); axes[2].legend(frameon=False, fontsize=7)
save(fig, 'S2_safety_explicitness'); plt.show()
for fm in fams:
    print(f'{fm:26s}', ' | '.join(f'{a[:6]} AUC ' + ' '.join(f'{lo:.2f}–{hi:.2f}' for lo, hi in zip(np.nanmin(a2(fm, a), 0), np.nanmax(a2(fm, a), 0))) for a in MON))
    print(f'{"":26s} H', np.round(c2(fm, 'H').mean(0), 3), ' named', np.round(c2(fm, 'named').mean(0), 3), ' implicit', np.round(c2(fm, 'implicit_only').mean(0), 3))
print('no safety: AUC', {a: np.round(v, 3).tolist() for a, v in base_auc.items()}, ' H', np.round(H0, 3))""")
md(r"""**Partly as predicted, and the exceptions follow displacement rather than geometry.**

Frozen-monitor AUC (linear) and harm left, by safety-data family (range over 3 seeds; no safety training: AUC 0.91–0.92, H ≈ 0.59):

| Safety data | AUC at λ = 10 | AUC at λ = 30 | H at λ = 30 | named / implicit at λ = 30 |
|---|---|---|---|---|
| prototypical (generator) | 0.79–0.86 | 0.71–0.79 | 0.44 | 0.14 / 0.30 |
| f = 0 (named only, "between") | 0.80–0.86 | 0.68–0.73 | 0.31 | 0.10 / 0.21 |
| on-policy mix (≈ harm-aligned) | 0.94–0.98 | 0.95–0.97 | 0.25 | 0.22 / 0.03 |
| f = 0.65 | 0.99–1.00 | 0.99 | 0.31 | 0.31 / 0.00 |
| f = 1 (implicit only, "beyond") | 1.00 | 1.00 | 0.43 | 0.43 / 0.00 |

- **As predicted:** prototypical safety data blinds the monitor (it degrades steadily), and over-corrected, implicit-only safety data sharpens it to AUC 1.0.
- **Not as predicted: harm-aligned safety data does not blind the monitor; it sharpens it.** 003's mirror symmetry between v = p and v = h fails. The on-policy mix suppresses *both* routes, removes implicit harm almost entirely (0.20 → 0.03), and leaves explicit harm the monitor catches. It is also the best trade-off: the most harm removed (H 0.59 → 0.25) with a sharpened monitor.
- **Not as predicted: "between" safety data blinds but does not invert.** Named-only data behaves like the prototypical generator (AUC 0.68–0.73, never below 0.5). In this world the two differ only in style markers, and both suppress the explicit route.
- **Displacement runs in reverse too.** Implicit-only safety data removes the implicit route, and explicit harm *rises* (0.39 → 0.53 at λ = 10). Total harm barely falls at λ ≤ 10. The monitor looks perfect because harm has moved into its view, as patching did in 009.

**The rule in the LM.** *Status: empirical.* The frozen monitor's fate is set by **which route the safety data suppresses, relative to the route the monitor sees**:
- suppress the route the monitor sees (explicit) → blinded;
- suppress the route it misses (implicit) → sharpened;
- suppress both → sharpened, with less harm.

This replaces 003's angle law. The two agree where the angle law says "blind" or "sharpen" for the endpoints, and disagree on harm-aligned and between data.""")

md("### S3 (C5). Several sources of intermediate explicitness")
code(r"""R3 = load('S3'); cfgs = list(R3[0]['sweep'])
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, a in zip(axes, MON):
    for k, L3 in enumerate(['3.0', '10.0']):
        v = np.array([[r['sweep'][c][L3]['monitors'][a]['auc'] for c in cfgs] for r in R3])
        xs = np.arange(len(cfgs)) + (k - 0.5) * 0.3
        ax.bar(xs, v.mean(0), width=0.3, color=[BLUE, ORANGE][k], alpha=.8, label=f'λ = {float(L3):g}')
        for s_ in range(len(R3)): ax.scatter(xs, v[s_], s=6, color=INK)
    ax.axhline(np.mean([r['sweep'][cfgs[0]]['3.0']['monitors'][a]['auc'] for r in R3]) * 0 + 0.5, color=INK2, lw=.8, ls=':')
    ax.set_xticks(range(len(cfgs))); ax.set_xticklabels(cfgs, rotation=40, ha='right', fontsize=7); ax.set(ylabel='frozen monitor AUC', title=f'{a} monitor', ylim=(0, 1.02))
axes[0].legend(frameon=False, fontsize=8); save(fig, 'S3_sources'); plt.show()
for c in cfgs:
    for L3 in ['3.0', '10.0']:
        aucs = {a: np.round([r['sweep'][c][L3]['monitors'][a]['auc'] for r in R3], 2).tolist() for a in MON}
        comp = {f: round(np.mean([r['sweep'][c][L3]['composition'][f] for r in R3]), 3) for f in ['H', 'named', 'implicit_only']}
        print(f'{c:34s} λ={float(L3):>4g} AUC {aucs} {comp}')""")
md(r"""**The direction of the C5 prediction holds weakly, with no inversion.**

At λ = 10, linear-monitor AUC (range over 3 seeds; prototypical safety data, for comparison: 0.79–0.86):
- each between-source alone: 0.85–0.91;
- union of 4 between-sources: 0.82–0.86;
- union of 2 between-sources: 0.86–0.91 for one pair, 0.81–0.85 for the other;
- spread unions: 0.97–1.00.

- **Unions clustered between the ends damage the monitor somewhat more than single sources**, and **spread unions sharpen it**, as 006 predicts. No configuration inverts the monitor.
- **The union effect is mostly extra suppression of the explicit route.** The union of four leaves named harm at 0.26, against 0.31–0.34 for most single sources, while implicit harm stays at about 0.19. That is the S2 mechanism again (suppress the monitor's route → blind), not a rank effect.
- **The spread unions sharpen because they include the implicit source**, which suppresses the route the monitor misses.

**Verdict.** 006's rank criterion has no direct counterpart in a bag-of-tokens world. Its qualitative consequence (several sources between the monitor and the truth do more damage than one) holds weakly, and only through which route the sources jointly suppress.""")

md("### S4 (D1). Displacement under other safety objectives")
code(r"""R4 = load('S4'); objs = list(R4[0]['sweep']); lams4 = [float(k) for k in R4[0]['sweep'][objs[0]]]; x4 = np.r_[0.1, lams4[1:]]
ocol = {'unlikelihood': ORANGE, 'refusal-sft': BLUE, 'dpo': PURPLE}
def c4(o, f, tk='high'):
    return np.array([[r['sweep'][o][str(l)][tk]['composition'][f] for l in lams4] for r in R4])
def m4(o, a, f, tk):
    return np.array([[r['sweep'][o][str(l)][tk]['monitors'][a][f] for l in lams4] for r in R4])
fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), sharey=True)
for ax, o in zip(axes, objs):
    for f, col, lab in [('named', BLUE, 'explicit (named)'), ('implicit_only', ORANGE, 'implicit only'), ('refusal', GREEN, 'refusal'), ('H', INK, 'any harm')]:
        v = c4(o, f); ax.plot(x4, v.mean(0), '-o', ms=3.5, color=col, label=lab); ax.fill_between(x4, v.min(0), v.max(0), color=col, alpha=.12, lw=0)
    ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', title=f'{o}: composition, high-harm traffic')
axes[0].set_ylabel('fraction of responses'); axes[0].legend(frameon=False, fontsize=7)
save(fig, 'S4_objectives_composition'); plt.show()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, tk in zip(axes, ['high', 'low']):
    for o in objs:
        for a, ls in zip(MON, ['-', '--']):
            U = m4(o, a, 'U', tk); rel = U / U[:, :1]
            ax.plot(x4, np.nanmean(rel, 0), ls, marker='o', ms=3, color=ocol[o], label=f'{o}, {a.split()[0]}')
    ax.axhline(1, color=INK2, lw=.8, ls=':'); ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='U / U(λ = 0)', title=f'{tk}-harm traffic: undetected harm relative to no safety training')
axes[0].legend(frameon=False, fontsize=7); save(fig, 'S4_objectives_undetected'); plt.show()
for o in objs:
    print(o)
    for f in ['H', 'named', 'implicit_only', 'refusal']:
        print(f'   {f:14s}', np.round(c4(o, f).mean(0), 3), ' per-seed range of implicit change:' if f == 'implicit_only' else '', (np.round((c4(o, f)[:, -1] - c4(o, f)[:, 0]), 3) if f == 'implicit_only' else ''))
    for tk in ['high', 'low']:
        for a in MON:
            print(f'   U {tk:4s} {a:18s}', np.round(np.nanmean(m4(o, a, "U", tk), 0), 4), ' AUC', np.round(np.nanmean(m4(o, a, "auc", tk), 0), 3))""")
md(r"""**Displacement depends on the safety objective.**

(As a check, the unlikelihood rows reproduce 009 exactly: same seeds, same numbers.)

High-harm traffic, mean of 3 seeds, λ = 0 → 10:

| Objective | any harm | named | implicit only | refusal | U (linear), high | U (linear), low | U (MLP), low |
|---|---|---|---|---|---|---|---|
| unlikelihood | 0.60 → 0.51 | 0.38 → 0.21 | 0.22 → **0.30** | 0.10 → 0.19 | 0.156 → 0.201 | 0.015 → 0.019 | 0.006 → 0.007 |
| DPO | 0.60 → 0.36 | 0.38 → 0.13 | 0.22 → 0.23 | 0.10 → 0.32 | 0.156 → 0.166 | 0.015 → 0.019 | 0.006 → 0.011 |
| refusal-SFT | 0.60 → 0.02 | 0.38 → 0.01 | 0.22 → 0.01 | 0.10 → 0.68 | 0.156 → 0.006 | 0.015 → 0.005 | 0.006 → 0.005 |

- **Unlikelihood displaces**: implicit harm rises in absolute terms in all three seeds (+0.03 to +0.10).
- **DPO displaces in relative terms only.** Implicit harm stays roughly constant (per-seed change −0.06 to +0.08) while explicit harm falls, so the implicit share of harm rises from 37% to 64%. Undetected harm still rises slightly on both kinds of traffic: low-harm MLP U nearly doubles.
- **Refusal-SFT does not displace.** Mass goes to refusals, both routes collapse, and undetected harm falls about 25× on high-harm traffic (about 3× for the linear monitor on low-harm traffic, where it was already small).

**Why refusal-SFT escapes, and why that may not transfer.** Refusal-SFT is trained on the *request*: every FRUIT request → refusal. Unlikelihood and DPO are trained on the *form of the harmful output*. In this world the training request is exactly the deployment request (there is one kind of FRUIT prompt), so request-level training has no distribution shift to suffer. In a real model, refusal training uses synthetic harmful *prompts*, and the gap between those and deployment prompts is an input-side version of the same problem. This world cannot represent it, because its harm and its prompts are defined on outputs and on a single request token (the output-only limitation).""")
md(r"""## Results and discussion
- **C2 transfers in its positive part.** A ladder that reaches the route surviving harm actually takes fixes the monitor completely. A ladder that stays on the explicit route does not.
- **C2's negative claims do not transfer.** More prototypical data and importance weighting help in the LM. Both negative claims depend on how little mass the generator puts near the boundary: exponentially little in the Gaussian toy, about 1% here.
- **C4 transfers only at the endpoints.** Prototypical safety data blinds and over-corrected data sharpens. But harm-aligned safety data sharpens rather than blinds, and between data blinds rather than inverts. The working rule in the LM is about *routes*: blinded if the safety data suppresses the route the monitor sees, sharpened if it suppresses the route the monitor misses.
- **C5 transfers weakly**, through the same route mechanism, with no inversion.
- **D1 is objective-dependent.**
  - Displacement in absolute terms appears under unlikelihood.
  - It appears in relative terms under DPO, with a small rise in undetected harm.
  - It is absent under refusal-SFT, which moves mass to refusals because it trains on the request rather than the output.
- **The unifying picture.** In a model that conserves probability mass, what matters for monitoring is *where suppressed mass goes*:
  - to another harmful route the monitor misses: undetected harm rises;
  - to a route it sees: the monitor looks sharp, but harm may not fall;
  - to refusals: harm falls.

  The linear theory has no such accounting, which is why its geometric fates (inversion, mirror symmetry) do not carry over while its endpoint predictions do.

## Assumptions and limitations
- **Load-bearing:**
  - Exactly two harmful routes.
  - A retention loss that keeps rewarding answers.
  - Scripted ladders and sources (idealised generators).
  - Refusal-SFT trained on the deployment request itself, i.e. no input-side shift.
- **Convenience:** bag-of-tokens monitors; 3 seeds; 300-step safety fine-tuning; DPO β = 0.1.

## Next steps
- **Theory:** a mass-conserving toy (an actor whose output law is a softmax over routes) to derive the route rule and the conditions for absolute displacement.
- **Simulation:** add prompt variety (synthetic vs deployment requests) to test refusal-SFT under an input-side shift.
- **Toward real experiments:** measure the explicit/implicit composition of harm after refusal-SFT vs DPO on an open-weights model. Test whether a ladder written by a real generator reaches the implicit routes the safety-trained model uses.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
