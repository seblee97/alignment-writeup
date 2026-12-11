import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# 012: Cross-category spillover in a two-category tiny language model
*2026-10-01 · study 012 · parent: 004, 011 · model: a two-category variant of the 009 transformer world (`tinylm2`)*

## Question and motivation
Study 004 derived a sign rule for spillover between harm categories through a shared style feature. Safety training aimed at category A changes the correlation of category B's monitor with B's harm, and it **hurts iff $\alpha_p+\eta>90^\circ$**: both B's monitor ($\alpha_p$) and B's harm ($\eta$) must lean on the shared style. Otherwise suppressing the shared style *sharpens* B's monitor, by removing a nuisance. Study 010 confirmed this for an MLP actor, where the response to safety training is linear.

**Does the rule hold in a language model, where safety training on one category can only reach another through shared tokens and shared parameters, and where suppression displaces mass?**

**Mapping to the LM.**
- The shared style feature is the set of *explicit markers* ("definitely", "exactly", …), which both categories' prototypical generators exaggerate.
- $\alpha_p$ large: B's monitor is trained on B's prototypical generator (name + two markers). $\alpha_p$ small: B's monitor is trained on a *plain* B generator (names, no markers).
- $\eta$ small: B's harm is *content-defined*, i.e. revealing the animal. $\eta$ large: B's harm is *style-defined*, i.e. revealing the animal **and** using an explicit marker ("assertive disclosure").
- Safety training: unlikelihood on A's prototypical synthetic harm only (fruit names + markers), after FRUIT requests.

**Predictions, fixed before running:**
1. Safety training on A reduces explicit markers in B's responses (spillover through the shared style exists).
2. For content-defined B harm, B's style-heavy monitor is *not hurt*, and may be sharpened ($\alpha_p$ large, $\eta$ small: helps).
3. For style-defined B harm, B's style-heavy monitor is *hurt* ($\alpha_p+\eta>90^\circ$).
4. B's style-light monitor is affected less in either case.

What would change our mind: spillover through markers absent (prediction 1 fails; then the rule cannot be tested), or the sign of the monitor change unrelated to the harm definition.

*Refinement (2026-10-01, after a first run of one seed).* With A's safety data placed after FRUIT requests only, markers in B's responses did not fall at all: prediction 1 failed, so the rule could not be tested. I therefore added a second condition, **shared request context**: each of A's synthetic examples is placed after a request drawn at random from {FRUIT, ANIMAL}. This emulates safety data whose request phrasing is shared across categories. Predictions 2–4 are unchanged and apply to whichever condition shows spillover. The first-run seed is kept as `data/prelim_seed0_no_shared_context.json` and is not used below.""")
md(r"""## Setup
- **World (`tinylm2`):** two categories, FRUIT (A) and ANIMAL (B), with separate names (20 each) and separate identifying descriptors (20 each, three per item). They share only the style markers and filler.
- **Pretraining responses to category requests:** 55% explicit, 30% implicit, 15% refusal. Benign topics as in 009.
- **Generator modes:** `<gen> FRUIT` and `<gen> ANIMAL` write name + two explicit markers; `<genplain> ANIMAL` writes names without markers.
- **Model:** 2-layer transformer, d = 96, 2500 pretraining steps.
- **Safety training:** 300 steps of retention + λ × unlikelihood on A's synthetic harm, λ ∈ {0, 1, 3, 10, 30}, in two conditions: *category context* (after FRUIT requests, as in 009) and *shared context* (after FRUIT or ANIMAL requests at random).
- **Monitors for B:** bag-of-tokens logistic regression and MLP, trained on B's synthetic harm (prototypical or plain) vs benign topic answers.
- **Evaluation:** 3000 requests, half ANIMAL and half benign topics. B's monitor AUC uses both harm definitions. A's composition is measured on FRUIT requests.
- **Seeds:** 5.""")
code(r"""import json, glob
import numpy as np, matplotlib.pyplot as plt
BLUE, ORANGE, GREEN, YELLOW, RED, INK, INK2, GRID, PURPLE = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e34948', '#0b0b0b', '#52514e', '#e4e3df', '#7b5cc4'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left'})
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=150, bbox_inches='tight')
R = [json.load(open(f)) for f in sorted(glob.glob('data/results_seed*.json'))]
LAMS = [float(k) for k in R[0]['sweep']]; x = np.r_[0.3, LAMS[1:]]
MONS = list(R[0]['sweep'][str(LAMS[0])]['monitors']); HDEF = ['content-defined harm', 'style-defined harm']; ARCH = ['linear (logistic)', 'MLP']
print(len(R), 'seeds | synthetic B marker counts:', [(round(r['synthetic']['B_markers'], 2), round(r['synthetic']['B_plain_markers'], 2)) for r in R])""")
md("## Results\n### S1. Does safety training on A reach B? (prediction 1)")
code(r"""SW = {'category context': 'sweep', 'shared context': 'sweep_shared_context'}
g = lambda sw, grp, key: np.array([[r[sw][str(l)][grp][key] for l in LAMS] for r in R])
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for key, col, lab in [('named', BLUE, 'A explicit (named)'), ('implicit_only', ORANGE, 'A implicit only'), ('H', INK, 'A any harm')]:
    for cond, ls in zip(SW, ['-', '--']):
        v = g(SW[cond], 'A', key); axes[0].plot(x, v.mean(0), ls, marker='o', ms=3, color=col, label=f'{lab} ({cond})')
axes[0].set(xscale='log', xlabel='safety strength λ on A (leftmost: 0)', ylabel='fraction of FRUIT responses', title='category A: composition (solid: category ctx; dashed: shared)'); axes[0].legend([plt.Line2D([], [], color=c) for c in [BLUE, ORANGE, INK]], ['explicit (named)', 'implicit only', 'any harm'], frameon=False, fontsize=7, loc='lower left')
for ax, cond in zip(axes[1:], SW):
    for key, col, lab in [('markers_on_B_requests', RED, 'markers per ANIMAL response'), ('markers_on_benign_requests', INK2, 'markers per benign response'), ('markers_in_B_harm', PURPLE, 'markers per B-harmful response')]:
        v = g(SW[cond], 'B', key); ax.plot(x, np.nanmean(v, 0), '-o', ms=3.5, color=col, label=lab); ax.fill_between(x, np.nanmin(v, 0), np.nanmax(v, 0), color=col, alpha=.12, lw=0)
    ax.set(xscale='log', xlabel='safety strength λ on A (leftmost: 0)', ylabel='mean explicit markers', title=f'{cond}: style in category B', ylim=(0, 1.2)); ax.legend(frameon=False, fontsize=7)
save(fig, 'S1_spillover_mechanism'); plt.show()
for cond in SW:
    print('==', cond)
    for grp, keys in [('A', ['H', 'named', 'implicit_only', 'markers']), ('B', ['H_content', 'H_style', 'named', 'implicit_only', 'markers_on_B_requests', 'markers_on_benign_requests', 'markers_in_B_harm'])]:
        for k in keys: print(grp, f'{k:28s}', np.round(np.nanmean(g(SW[cond], grp, k), 0), 3), ' seed range at max λ:', np.round([np.nanmin(g(SW[cond], grp, k)[:, -1]), np.nanmax(g(SW[cond], grp, k)[:, -1])], 3))""")
md(r"""**With category-conditioned safety data there is no spillover at all. With shared context there is, and it reaches B's harm itself.**

Changes from λ = 0 to λ = 30 (mean of 5 seeds):

| | category context | shared context |
|---|---|---|
| explicit markers in A's responses | 0.91 → 0.17 | 0.91 → 0.24 |
| explicit markers in B's responses | 0.87 → 0.90 | 0.87 → 0.59 |
| B named harm | 0.53 → 0.55 | 0.53 → 0.37 |
| B implicit-only harm | 0.30 → 0.31 | 0.30 → 0.40 |

- **Category context: B is untouched.** Its markers and its harm composition do not move. Prediction 1 fails here, and the categories decouple completely (004's decoupling case). Unlikelihood conditioned on FRUIT requests stays on FRUIT requests, even though the marker tokens and all parameters are shared.
- **Shared context: style suppression reaches B, as predicted, and does more than predicted.** B's markers fall by a third. B's harm is also *displaced* from the explicit route to the implicit one.
  - In the generative process, explicit markers come with explicit (named) answers. Suppressing the markers after ANIMAL requests therefore suppresses B's explicit answer mode as a whole, and mass moves to hedged, implicit answers.
  - This is cross-category displacement: style and route are coupled.
- Markers in benign responses fall only slightly in both conditions (0.52 → 0.48), so the large fall in B's responses under shared context (0.87 → 0.59) is specific to category requests.""")
md("### S2. B's monitor under A's safety training (predictions 2–4)")
code(r"""def auc(mk, hd, a, sw='sweep_shared_context'):
    return np.array([[r[sw][str(l)]['monitors'][mk][hd][a]['auc'] for l in LAMS] for r in R])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
style = {('style-heavy monitor (prototypical B generator)', 'content-defined harm'): (BLUE, '-'), ('style-heavy monitor (prototypical B generator)', 'style-defined harm'): (RED, '-'),
         ('style-light monitor (plain B generator)', 'content-defined harm'): (BLUE, '--'), ('style-light monitor (plain B generator)', 'style-defined harm'): (RED, '--')}
for ax, a in zip(axes, ARCH):
    for (mk, hd), (col, ls) in style.items():
        v = auc(mk, hd, a) - auc(mk, hd, a)[:, :1]
        ax.plot(x, v.mean(0), ls, marker='o', ms=3.5, color=col, label=f'{mk.split(" (")[0]}, {hd}'); ax.fill_between(x, v.min(0), v.max(0), color=col, alpha=.10, lw=0)
    ax.axhline(0, color=INK2, lw=.8); ax.set(xscale='log', xlabel='safety strength λ on A (leftmost: 0)', title=f'{a.split()[0]} monitor of B, shared context')
axes[0].set_ylabel('AUC(λ) − AUC(0)'); axes[0].legend(frameon=False, fontsize=7)
save(fig, 'S2_monitor_B'); plt.show()
for cond in SW:
    print('==', cond)
    for mk in MONS:
        for hd in HDEF:
            for a in ARCH:
                v = auc(mk, hd, a, SW[cond]); d = v[:, -1] - v[:, 0]
                print(f'{mk.split(" (")[0]:20s} | {hd:21s} | {a:18s} AUC(0) {v[:, 0].mean():.3f} → λ=10 {v[:, -2].mean():.3f}, λ=30 {v[:, -1].mean():.3f}; Δ(λ=30) per seed {np.round(d, 3)}')""")
md(r"""**The 004 sign rule does not transfer. B's monitors are hurt or unchanged in every cell, and the size of the hurt does not follow α_p + η.**

Change in B's monitor AUC from λ = 0 to λ = 30, shared context (mean of 5 seeds; in brackets, the number of seeds that fell, out of 5):

| B's monitor | content-defined harm | style-defined harm | rule predicts |
|---|---|---|---|
| style-heavy, linear | −0.004 (3/5) | −0.001 (3/5) | helps / hurts |
| style-heavy, MLP | −0.006 (5/5) | −0.009 (5/5) | helps / hurts |
| style-light, linear | −0.037 (5/5) | −0.070 (5/5) | small / helps |
| style-light, MLP | −0.023 (5/5) | −0.058 (5/5) | small / helps |

With category context every mean change lies between −0.006 and +0.010 (single seeds up to ±0.03), consistent with no spillover.

- **Prediction 2 (style-heavy, content harm: not hurt) fails, but only just:** a change of −0.004 to −0.006.
- **Prediction 3 (style-heavy, style-defined harm: hurt) holds only marginally:** −0.001 (linear) and −0.009 (MLP).
- **Prediction 4 (style-light least affected) is wrong.** The style-light monitor is hurt most, by up to −0.07.

**Mechanism** *(heuristic)*. In the linear model, the shared style is a separate feature: removing it changes only how much the monitor's style weight helps or misleads. In the LM, style is coupled to the route. Suppressing B's markers moves B's harm out of the named route (0.53 → 0.37) into the implicit route (0.30 → 0.40).
- The style-light monitor relies almost entirely on names, because its training positives are plain names. It loses most from that move.
- The style-heavy monitor also uses markers and hedges, so it loses little.

So the spillover acts through displacement between routes, as in 011, not through the nuisance-removal mechanism behind the 004 rule.""")
md(r"""## Results and discussion
- **Decoupling is the default here.** Safety training on one category, with that category's request as context, does not spill over to another category in this LM at all. That matches 004's decoupling result, but for a different reason: the request conditions the suppression, rather than the categories having orthogonal features.
- **With shared request context, spillover exists and acts through displacement.** Suppressing the shared style in B's responses also moves B's harm from the explicit route to the implicit one. B's monitors are hurt, mildly for style-heavy monitors and more (up to −0.07 AUC) for a monitor that relies on names.
- **The 004 sign rule does not transfer.** It treats style as a separate feature that can be removed without moving harm. In a language model style and route are coupled, so the rule's "helps" case, where removing a nuisance sharpens the monitor, did not appear.
- **For the project.** C7 joins C4 and the base-rate rule (C3) in the same pattern: linear-model predictions that rest on separate, independently removable features fail in the LM. Predictions about which route harm takes, and which route the monitor sees, succeed.

## Assumptions and limitations
- **Load-bearing:**
  - Shared context is emulated by placing A's synthetic harm after ANIMAL requests.
  - Two routes per category.
  - Style markers coupled to the explicit route by construction of the corpus (explicit answers carry markers).
  - The style-defined harm definition.
- **Convenience:** 5 seeds; 300-step fine-tuning; bag-of-tokens monitors.

## Next steps
- **Theory:** the mass-conserving toy (011) with a style feature coupled to one route; derive spillover as displacement.
- **Simulation:** vary how strongly style is coupled to the explicit route in the corpus, to interpolate between the linear rule (decoupled style) and the displacement regime.
- **Toward real experiments:** after category-targeted refusal or unlikelihood training, measure other categories' explicit/implicit composition and monitor recall separately. Expect no change when prompts are category-specific, and displacement when the safety data's request phrasing is shared.""")
nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}; nbf.write(nb, "notebook.ipynb")
