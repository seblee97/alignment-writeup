# 012: Cross-category spillover in a two-category tiny language model
*2026-10-01 · complete · Parent: 004, 011 · Model: two-category variant of the 009 world (`tinylm2`), not spec v1*

## Question
Does 004's spillover sign rule hold in a language model? The rule says that safety training on category A hurts category B's monitor through a shared style iff α_p + η > 90°, and otherwise sharpens it.

The test world has FRUIT (A) and ANIMAL (B) categories that share only explicit/hedging style markers. B's monitor leans on style (prototypical generator) or not (plain generator). B's harm is content-defined or style-defined ("assertive disclosure").

## Key findings
- **With category-conditioned safety data there is no spillover at all.** Unlikelihood on A's synthetic harm after FRUIT requests cuts A's markers from 0.91 to 0.17 but leaves B's markers (0.87 → 0.90), B's harm composition and B's monitors unchanged (mean |ΔAUC| ≤ 0.01; single seeds up to 0.03). The categories decouple. — *empirical* — [fig](figures/S1_spillover_mechanism.png)
- **With shared request context, style suppression does reach B (markers 0.87 → 0.59), and it displaces B's harm.** B's named harm falls from 0.53 to 0.37 and implicit harm rises from 0.30 to 0.40. In the generative process, style is coupled to the explicit route, so suppressing it moves B's harm to the other route. — *empirical; mechanism heuristic*
- **The 004 sign rule does not transfer.** Every B monitor is hurt or unchanged.
  - The style-heavy monitor changes by −0.001 to −0.009 under both harm definitions.
  - The style-light monitor, which the rule expected to be least affected, is hurt most (−0.02 to −0.07, in 5/5 seeds). It relies on names, and names are what moved.
  - The rule's "helps" case, sharpening by removing a nuisance, never appears.

  — *empirical* — [fig](figures/S2_monitor_B.png)

## Takeaway for the phenomenon
In a language model, cross-category side effects of safety training depend on whether the safety data's request context is shared. If it is not, categories are isolated. If it is, the side effect is *displacement* of the other category's harm into routes its monitor sees less, not the feature-removal mechanism of the linear rule. Per-category monitoring after category-targeted safety training should therefore check the other categories' harm composition, not just their monitor metrics.

## Significance
- It fills the last LM cell of the findings table (C7).
- With C3's base-rate rule and C4's mirror symmetry and inversion, C7 shows a consistent pattern. Linear predictions built on independently removable features fail in the LM. Predictions about which route harm takes, relative to the route the monitor sees, succeed.

## Novelty
Cross-category displacement under shared-context safety data is, as far as I know, unreported. Confidence is low, and it is untested in real models.

## Publishability
Part of the model-organism section, as a short subsection. Not on its own.

## Assumptions
- Shared context emulated by placing A's synthetic harm after ANIMAL requests — load-bearing.
- Style coupled to the explicit route in the corpus — load-bearing; it creates the displacement channel.
- Two routes per category; style-defined harm as "reveal + explicit marker" — load-bearing.
- 5 seeds, bag-of-tokens monitors, 300-step fine-tuning — convenience.

## Changes to model spec
None to v1. New world `tinylm2`.

## Code changes
New `src/actmon/tinylm2.py`. `tinylm2.safety_train` has a `context_cats` option for shared request context.

## Caveats & open issues
- **The design was refined after a first one-seed run showed no spillover.** The shared-context condition was added then. The prediction for it was unchanged, and the first run is kept separately (`data/prelim_seed0_no_shared_context.json`).
- Effect sizes for the style-heavy monitor are small (< 0.01 AUC).

## Next steps
- **Theory:** a mass-conserving toy with a style feature coupled to one route; derive spillover as displacement.
- **Simulation:** vary the coupling of style to the explicit route, to interpolate between the linear rule and the displacement regime.
- **Toward real experiments:** after category-targeted safety training, measure other categories' explicit/implicit composition as well as monitor recall. Expect isolation with category-specific prompts and displacement with shared phrasing.
