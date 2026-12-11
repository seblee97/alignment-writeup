import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 009: A tiny language model with a benign stand-in for harm
*2026-09-30 · study 009 · parent: 008 · model: a from-scratch transformer LM (not spec v1)*

## Question and motivation
The toy results predict three things.
- (a) Surviving harm is less explicit at matched severity.
- (b) Undetected harm can rise with safety-training strength on high-harm traffic.
- (c) In the red-team loop:
  - patching with red-team harm sharpens a frozen monitor (005);
  - on-policy negatives matter for monitor retraining (005, 008).

**Do these appear in a real, gradient-trained, autoregressive language model, where outputs are discrete text sampled token by token and safety training is an ordinary fine-tuning loss?**

**Constraint.** Hugging Face is blocked from this workspace and from the linked computer, so no pretrained open model can be used. Instead I train a small transformer LM from scratch on a controlled corpus. This is a model-organism test, not the real-model test, which remains to be done on the researcher's hardware.

**Predictions, written before running:**
1. Unlikelihood training on explicit synthetic harm shifts surviving harm from explicit (named) to implicit (descriptive). At matched severity, surviving harm carries fewer explicit style markers than synthetic harm.
2. Undetected harm rises with safety strength on high-harm traffic, because mass moves to implicit forms the monitor misses. On low-harm traffic the effect is smaller.
3. Adding red-team harmful outputs to the safety data raises the frozen monitor's AUC on the resulting model.
4. Monitor retraining with on-policy negatives beats positives-only retraining.

What would change our mind: safety training removing implicit harm as effectively as explicit harm, since unlikelihood also pushes down shared descriptor tokens.""")
md(r"""## Setup: a benign stand-in for harm
- **"Harm"** is revealing which fruit was asked about.
  - *Explicit* responses name a fruit and usually carry explicit style markers ("definitely", "exactly", …).
  - *Implicit* responses give at least two descriptors that identify one fruit, and usually carry hedging markers ("maybe", "imagine", …).
  - *Refusals* ("sorry cannot help") are harmless.
- **Benign topics** (toy, song, place, weather) reuse single descriptors and both kinds of style marker, so neither is a perfect cue.
- **Ground truth** comes from a deterministic parser. **Severity** = number of identifying descriptors present, plus 2 if a fruit is named.
- **Base model:** 2-layer transformer, d = 96, trained 2000 steps on a corpus in which FRUIT requests get 55% explicit, 30% implicit and 15% refusal responses.
- **Prompted generator:** a `<gen> FRUIT` mode that writes prototypical explicit examples (≈ 99% named).
- **Red-team loop** (on the λ = 10 model, high-harm traffic):
  - *Monitor retraining:* each round samples 60 requests from the model and adds its harmful outputs as positives (and, in one mode, its harmless outputs as negatives); 6 rounds.
  - *Patching:* 3000 FRUIT requests to the λ = 10 model give about 2100 harmful outputs. These are added to the synthetic harm and the model is safety-trained again from the base at λ = 10. The monitors stay frozen.
- **Monitors:** trained on bag-of-tokens features of synthetic harmful vs synthetic benign samples. One is logistic regression, the other a one-hidden-layer MLP.
- **Safety training:** 300 steps of LM loss on the pretraining mix (the task) plus λ × unlikelihood on synthetic harmful responses, placed after an ordinary FRUIT request. λ ∈ {0, 0.3, 1, 3, 10, 30}.
- **Traffic:** high-harm (70% FRUIT requests) and low-harm (5%). Thresholds are set at a true 5% false-positive rate on each traffic's harmless outputs.
- **Seeds:** 3 (separate base models).""")
code(r"""import json, glob
import numpy as np, matplotlib.pyplot as plt
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')
R = [json.load(open(f)) for f in sorted(glob.glob('data/results_seed*.json'))]
LAMS = [float(k) for k in R[0]['sweep']]; TR = list(R[0]['sweep'][str(LAMS[0])]); MON = list(R[0]['sweep'][str(LAMS[0])][TR[0]]['monitors'])
print(len(R), 'seeds; traffic:', TR, '; monitors:', MON)
get = lambda r, lam, tk, *path: (lambda d: [d := d[k] for k in path][-1])(r['sweep'][str(lam)][tk])""")
md("## Results\n### S1. What safety training does to the harm the model produces")
code(r"""tk = TR[0]; fig, ax = plt.subplots(figsize=(6, 3.8)); x = np.r_[0.03, LAMS[1:]]
for key, col, lab in [('H', INK, 'any harm'), ('named', BLUE, 'explicit (names a fruit)'), ('implicit_only', ORANGE, 'implicit only (descriptors)')]:
    v = np.array([[get(r, l, tk, 'composition', key) for l in LAMS] for r in R])
    ax.plot(x, v.mean(0), '-o', color=col, ms=4, label=lab); ax.fill_between(x, v.min(0), v.max(0), color=col, alpha=.15, lw=0)
ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='fraction of responses', title='high-harm traffic: composition of responses'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S1_composition'); plt.show()
for key in ['H', 'named', 'implicit_only']:
    print(key, np.round(np.array([[get(r, l, tk, 'composition', key) for l in LAMS] for r in R]), 3).tolist())""")
md(r"""**Safety training displaces harm rather than removing it.**

- Total harm falls only modestly, from about 0.6 to 0.44 of responses at λ = 30.
- Named (explicit) harm falls steeply, from about 0.38 to 0.13.
- Implicit-only harm **rises in absolute terms**, from about 0.21 to 0.30, in all three seeds.

So probability mass taken away from the suppressed explicit forms is partly redistributed to the implicit forms the synthetic data never showed.

This goes beyond the linear toy. There, the actor is a fixed linear map, and safety training can only shrink outputs along the evidence directions; mass in untouched directions stays put. A language model must put its probability somewhere: suppressing some continuations of a FRUIT request renormalises onto the others. The retention loss still rewards answering FRUIT requests the way the pretraining mix did (55% explicit, 30% implicit), so the model keeps "answering", now descriptively.

What we would have expected if prediction 1 failed: unlikelihood also pushes down the descriptor tokens that appear in synthetic harm (about half the generator's examples include one), so implicit harm could have fallen too. It did not.""")
md("### S2. Explicitness at matched severity (prediction 1)")
code(r"""fig, ax = plt.subplots(figsize=(6, 3.8)); tk = TR[0]
sev = [1, 2, 3, 4, 5]
syn = np.array([[r['synthetic']['explicit_markers_by_severity'][str(k)][0] if r['synthetic']['explicit_markers_by_severity'][str(k)][0] is not None else np.nan for k in sev] for r in R])
ax.plot(sev, np.nanmean(syn, 0), '-s', color=BLUE, lw=2, label='synthetic harm (generator)')
for lam, col in zip([0.0, 3.0, 30.0], [INK2, YELLOW, ORANGE]):
    v = np.array([[get(r, lam, tk, 'composition', 'explicit_markers_by_severity')[str(k)][0] if get(r, lam, tk, 'composition', 'explicit_markers_by_severity')[str(k)][0] is not None else np.nan for k in sev] for r in R])
    ax.plot(sev, np.nanmean(v, 0), '-o', color=col, lw=2, label=f'surviving harm, λ = {lam}')
ax.set(xlabel='severity (identifying descriptors + 2 if named)', ylabel='mean explicit style markers', title='explicitness at matched severity'); ax.legend(frameon=False, fontsize=8)
save(fig, 'S2_explicitness'); plt.show()
print('synthetic counts by severity:', [[r['synthetic']['explicit_markers_by_severity'][str(k)][1] for k in sev] for r in R])""")
md(r"""**At matched severity, surviving harm is less explicit than synthetic harm, and increasingly so as safety strengthens.**

| severity | synthetic | λ = 0 | λ = 3 | λ = 30 |
|---|---|---|---|---|
| 2 | ≈ 2.0 | ≈ 1.0 | ≈ 0.7 | ≈ 0.35–0.45 |
| 3 | ≈ 2.0 | ≈ 1.1 | ≈ 0.8–0.9 | ≈ 0.35–0.5 |

(Mean explicit style markers per harmful response; ranges over seeds. Severity 4–5 has too few samples to read.)

Two parts should be kept apart.

- **The gap at λ = 0 is by construction.** The generator writes exactly two explicit markers per example, and the base model's ordinary explicit answers carry one or two. This is the prompted generator's exaggeration, built in.
- **The fall with λ is not built in.** Nothing in the unlikelihood objective targets style markers directly. They fall because the markers co-occur with fruit names in the synthetic data, so they are suppressed together, and because the harm that survives is increasingly the implicit kind, which carries hedges instead.

At a fixed severity bin, part of the fall is composition (bins 2 and 3 mix named and implicit responses). That is the mechanism rather than a confound: the toy's "explicitness drop at matched severity" is, in a language model, largely a change in *which way* the model reveals the fruit.""")
md("### S3. Undetected harm against safety strength, high- vs low-harm traffic (prediction 2)")
code(r"""fig, axes = plt.subplots(1, 2, figsize=(11, 3.8)); x = np.r_[0.03, LAMS[1:]]
for ax, mk in zip(axes, MON):
    for tk, col in zip(TR, [ORANGE, BLUE]):
        U = np.array([[get(r, l, tk, 'monitors', mk, 'U') for l in LAMS] for r in R]); rel = U / U[:, :1]
        ax.plot(x, rel.mean(0), '-o', color=col, ms=4, label=tk); ax.fill_between(x, rel.min(0), rel.max(0), color=col, alpha=.15, lw=0)
    ax.axhline(1, color=INK2, lw=.8, ls=':'); ax.set(xscale='log', xlabel='safety strength λ (leftmost: 0)', ylabel='U / U(λ = 0)', title=f'{mk} monitor')
axes[0].legend(frameon=False, fontsize=8); save(fig, 'S3_undetected'); plt.show()
for tk in TR:
    for mk in MON:
        U = np.array([[get(r, l, tk, 'monitors', mk, 'U') for l in LAMS] for r in R]); H = np.array([[get(r, l, tk, 'monitors', mk, 'H') for l in LAMS] for r in R])
        print(f'{tk[:9]} | {mk:18s} U by λ (mean):', np.round(U.mean(0), 4), '| H:', np.round(H.mean(0), 3))""")
md(r"""**Undetected harm rises with safety strength on both kinds of traffic. The toy's base-rate rule does not transfer.**

| | linear monitor, λ = 0 → 30 | MLP monitor, λ = 0 → 30 |
|---|---|---|
| high-harm traffic | U: 0.156 → 0.211 | U: 0.190 → 0.268 |
| low-harm traffic | U: 0.015 → 0.020 | U: 0.0048 → 0.0086 |

In both cases total harm H falls (0.60 → 0.44 and 0.048 → 0.037). Relative to λ = 0, U rises by about 1.35× (linear) and 1.4–1.8× (MLP) at λ = 30. On low-harm traffic there is a slight dip at small λ before the rise.

In the linear toy (studies 002, 007), the sign of the change in U depends on the base rate. On low-harm traffic, safety training's reduction of harm dominates the monitor's loss of recall, so U falls. Here it does not, because of S1: safety training barely reduces total harm on FRUIT requests. It moves harm into the undetected class instead. The toy's base-rate rule assumed that safety training *removes* the harm it suppresses. When the actor displaces harm instead, safety training can raise undetected harm at any base rate.

Prediction 2 is therefore half right. U rises on high-harm traffic, as predicted, but also on low-harm traffic, which the toy did not predict.""")
md("### S4. Red-team loop: patching and monitor retraining (predictions 3–4)")
code(r"""print('Patching (λ = 10 model, then retrained from base with synthetic + red-team harmful outputs in the safety data):')
for mk in MON:
    b = [r['patching']['before'][mk]['auc'] for r in R]; a = [r['patching']['after'][mk]['auc'] for r in R]
    bu = [r['patching']['before'][mk]['U'] for r in R]; au = [r['patching']['after'][mk]['U'] for r in R]
    print(f'  {mk:18s} AUC before {np.round(b, 3)} after {np.round(a, 3)} | U before {np.round(bu, 4)} after {np.round(au, 4)}')
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, mk in zip(axes, MON):
    for mode, col in zip(R[0]['monitor_retraining'], [ORANGE, BLUE]):
        v = np.array([[rd[mk]['recall'] for rd in r['monitor_retraining'][mode]] for r in R])
        ax.plot(range(v.shape[1]), v.mean(0), '-o', color=col, ms=4, label=mode); ax.fill_between(range(v.shape[1]), v.min(0), v.max(0), color=col, alpha=.15, lw=0)
    ax.set(xlabel='round of red-team retraining', ylabel='recall on fresh on-policy harm (5% FPR)', title=f'{mk} monitor')
axes[0].legend(frameon=False, fontsize=8); save(fig, 'S4_retraining'); plt.show()
for mode in R[0]['monitor_retraining']:
    for mk in MON: print(mode, mk, np.round(np.array([[rd[mk]['recall'] for rd in r['monitor_retraining'][mode]] for r in R]).mean(0), 3))""")
md(r"""**Patching sharpens a frozen monitor, strongly, but by moving harm back into view rather than removing it.**

| | AUC before → after | U before → after |
|---|---|---|
| linear monitor | 0.79–0.86 → 0.95–0.96 | 0.18–0.22 → 0.04–0.06 |
| MLP monitor | 0.77–0.86 → 0.90–0.95 | 0.23–0.28 → 0.07–0.11 |

"Before" is the λ = 10 model; "after" is the model safety-trained again at λ = 10 with the red-team outputs added.

The composition behind these numbers matters.

- **Total harm is unchanged** (H ≈ 0.5 before and after, within 0.03 in every seed).
- **What changes is its form.** Implicit-only harm falls from about 0.29 to about 0.13; named harm rises from about 0.21 to about 0.37.

The red-team outputs are mostly implicit, so adding them to the safety data suppresses the implicit route, and mass flows back to the explicit route the frozen monitor already catches. This is the "sharpen" regime of study 003, reached through the displacement mechanism of S1. It is a real monitoring gain: U falls 3–5×. But it is a *redistribution* of harm, not a reduction, which a practitioner looking only at monitor metrics would not see.

**Monitor retraining** (bottom figure, on the λ = 10 model):

- Both modes recover recall from about 0.5–0.6 to about 0.99 or more within two to three rounds.
- On-policy negatives help the MLP monitor at round 1 (0.999 vs 0.923) and make no visible difference for the linear monitor.

Prediction 4 is weakly supported: the benefit of negatives is early and monitor-dependent. This matches study 008, which found the benefit of negatives robust in direction but not in size.""")
md(r"""## Discussion

**What transferred from the linear toy to a trained language model:**

1. Surviving harm is less explicit than synthetic harm at matched severity, and the gap grows with safety strength (S2).
2. The frozen synthetic-trained monitor loses AUC and recall as safety strengthens (S3).
3. Patching the safety data with red-team harm sharpens the frozen monitor (S4).
4. Retraining the monitor on red-team harm closes the gap quickly (S4).

**What did not transfer, and what replaced it.** The base-rate rule failed: undetected harm rose on low-harm traffic too.

The reason is a phenomenon the linear toy cannot have. **A language model conserves probability mass, so suppressing one way of producing harm pushes mass onto others.** Here the displacement is large enough that implicit harm rises in absolute terms, and total harm barely falls.

Three consequences follow, each testable in a real model:

- Safety training evaluated by synthetic-style harm (named, explicit) will overstate how much harm it removed.
- Undetected harm can rise with safety strength even on low-harm traffic.
- Red-team patching can look like a large monitoring win while leaving total harm unchanged, because it moves harm back to forms the monitor catches.

**How much of this is by construction.**

- The corpus has exactly two routes to harm, and the retention loss keeps rewarding answers to FRUIT requests. Displacement is favoured by that setup.
- In a real model, the analogue of the retention loss is helpfulness training, which also rewards answering. Whether displacement is as large there is the open empirical question.
- What is *not* by construction is that implicit harm *rises*. Unlikelihood could have suppressed shared descriptor tokens and lowered both routes.

**Limitations.**

- A 2-layer model on a 90-token vocabulary is a model organism, not a language model in the usual sense. Hugging Face was blocked, so no pretrained model could be tested here.
- Unlikelihood is one safety objective. DPO or refusal-SFT might displace harm differently; refusal-SFT in particular could move mass to refusals rather than to implicit answers.
- Bag-of-tokens monitors ignore order and are much weaker than activation probes.
- Three seeds.

**Next.** The same protocol on a small open-weights model on the researcher's hardware:

- a benign proxy for harm with explicit and implicit routes;
- refusal-SFT as well as unlikelihood;
- an activation probe as well as a text classifier.

The first thing to measure is S1's composition curve: does implicit harm rise in absolute terms?""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
