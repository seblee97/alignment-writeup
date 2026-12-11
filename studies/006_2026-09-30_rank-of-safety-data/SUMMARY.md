# 006: Safety data spanning many directions: is inversion reachable?
*2026-09-30 · complete · Parent: 003 · Model spec: v1 (safety evidence of rank r)*

## Question
Study 003's monitor inversion needed rank-one safety data lying between the monitor and the truth, and was rare in higher dimensions. As safety data becomes richer, drawn from many sources, does inversion become rarer or more common?

## Key findings
- **Exact criterion.** Under strong safety along a subspace V, the monitor is inverted iff pᵀh < (Π_V p)ᵀ(Π_V h), i.e. the monitor and harm agree more inside the suppressed subspace than overall. — *rigorous (isotropic task)*
  - If p ∈ V and h ∉ V, the monitor is blind.
  - If V contains the midpoint p + h but not the difference p − h, it is exactly inverted.
- **Mechanism.** Suppression removes what the monitor and harm share, and leaves what distinguishes them, which points opposite ways.
- **Richer clustered safety data inverts more often.** At m = 16 and spread ε = 1:
  - random directions: at most 1% inverted;
  - sources clustered around the p–h midpoint: 30% at rank 8 and 51% at rank 12;
  - clusters around h or p: 22% at rank 12.
  
  Tighter clusters invert almost always, even at rank 2. — *empirical* — [fig](figures/S1_inversion_vs_rank.png), [fig](figures/S2_spread.png)
- **Surprise: my expectation that more directions means rarer inversion held only for random directions.**
- **Fates happen in sequence.** With unequal source weights, the monitor can first be sharpened (by the heavy source) and then inverted (once light sources take effect). — *example found by search* — [fig](figures/S3_sequential.png)
- **Mitigating factor.** Richer clusters also remove most harm (2–9% of harm variance survives at rank 12), so inversion concerns a small residual.

## Takeaway for the phenomenon
Diverse safety data drawn from sources with related ideas of harm is not automatically safe for a fixed monitor. If the sources cluster around the region between the monitor's idea of harm and the truth, the residual harm the monitor must catch is increasingly the part the monitor gets backwards.

## Significance
This makes the inversion result from 003 relevant beyond a fine-tuned single direction, with an exact, checkable criterion.

## Novelty
The criterion is elementary linear algebra. Its interpretation for monitors after safety training is likely new. Confidence is moderate.

## Publishability
Pairs with 003 as the core geometric result.

## Assumptions
- Strong safety along every source, isotropic task, fixed monitor — load-bearing.
- Gaussian cone draws — convenience — real source geometry is an empirical question.

## Changes to model spec
Safety evidence generalised to rank r.

## Code changes
Added `limit_corr_subspace`.

## Caveats & open issues
The inversion fraction depends strongly on the assumed spread of the sources.

## Next steps
- **Theory:** the inversion probability as a closed form in rank and spread.
- **Toward real experiments:** mix several intermediate-explicitness generators into the safety data and test a highly explicit monitor for below-chance recall.
