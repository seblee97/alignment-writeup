# 004: Several harm categories: decoupling, spillover and masking
*2026-09-30 · complete · Parent: 003 · Model spec: v1 (union of K category halfspaces)*

## Question
Do the single-direction results of 001–003 survive several harm categories? Does safety training aimed at one category change how well another category's monitor works? This bears on multi-category monitors deployed after category-targeted safety training.

## Key findings
- **Decoupling.** With separate features, each category behaves exactly like the single-category model, and aggregate metrics are mixtures. — *rigorous; confirmed to machine precision*
- **Spillover follows the general first-order rule** dρ/dε = (pᵀh)[(vᵀp)² + (vᵀh)²] − 2(vᵀp)(vᵀh). Through a shared style feature it hurts category B's monitor iff **α_p + η > 90°**, where α_p and η are the angles at which B's monitor and B's harm load on the style. Otherwise it *sharpens* B's monitor, because it removes style as a nuisance. — *derived; 98% sign agreement with finite-strength simulation* — [fig](figures/S2_spillover_map.png)
- **Surprise: my prediction of cross-category blinding was wrong as a general claim.** Suppressing a shared, exaggerated style helps monitors of categories whose harm is mostly content. It hurts only when both monitor and harm lean on style. — *empirical + derived*
- **Masking is conditional.** One category's undetected harm can nearly double (1.9×) while the average rises only 1.15×, if other categories with comparable undetected harm are falling. With low-undetected-harm categories, the aggregate shows the rise. — *exact computation* — [fig](figures/S3_masking.png)
- **Random feature overlap.** Spillover hurts about half the time, with strength ∝ overlap². Inversion across categories is absent. — *empirical* — [fig](figures/S4_random_overlap.png)

## Takeaway for the phenomenon
Category-targeted safety training has side effects on other categories' monitors, and their sign follows geometry. Where generators exaggerate a shared style, as prompted generators do, safety training on one category usually *helps* the others, except for categories whose harm is itself stylistic. Per-category metrics are needed, because averages can partly mask a rise in one category.

## Significance
It shows the single-direction results generalise, and it adds a new, testable cross-category effect with a simple sign rule.

## Novelty
The spillover rule is a direct generalisation of 003. Its reading as a cross-category side effect of safety training on monitors is likely new. Confidence is moderate.

## Publishability
A section of a paper, not a standalone result.

## Assumptions
- Harm is a union of halfspaces — load-bearing — conjunctive harm (e.g. specific AND actionable) is not covered.
- Per-category monitors with separate false-positive budgets — load-bearing — a shared budget couples the categories further.
- One shared style feature and equal category geometry — convenience.

## Changes to model spec
Harm generalised to a union of K category halfspaces. v1 is the case K = 1.

## Code changes
Added `corr` and `first_order_dcorr` to `src/actmon/prompted.py`.

## Caveats & open issues
The masking demonstration depends on the chosen category mix.

## Next steps
- **Theory:** a shared false-positive budget across categories.
- **Toward real experiments:** after category-specific safety training, test whether the recall of other categories' monitors rises for content-defined categories and falls for style-defined ones.
