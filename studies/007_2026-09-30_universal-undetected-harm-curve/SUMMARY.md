# 007: A universal curve for undetected harm
*2026-09-30 · complete · Parent: 002 · Model spec: v1*

## Question
Where does undetected harm U peak under safety training, how high does it go, and can the whole curve U(λ) be described without 002's heuristic elasticity?

## Key findings
- **Exact collapse.** In the prototypical regime (λσ² ≪ 1), U depends on (λ, a, σ, θ, s) only through κ = r·tan θ and the plateau rarity u∞ = τ/(s sin θ): U = F(κ; u∞). — *rigorous; four very different geometries fall on one curve* — [fig](figures/S1_collapse.png)
- **Safety training walks along one curve.** Misalignment sets the start (κ₀ = tan θ), and prototype sharpness sets the furthest reachable point, κ_max = (1 + a²/σ²) tan θ. — *rigorous*
- **Common surviving harm gives no hump.** For u∞ ≲ 1 (plateau harm above about 16%), U rises monotonically to (1 − α)·Q(u∞). For rarer surviving harm, a peak appears at κ*(u∞); it moves earlier and grows sharply relative to the plateau, to about 20× at u∞ = 3. — *exact computation* — [fig](figures/S2_family.png)
- **Study 002's rise region follows from the curve.** It agrees with the exact initial slope in 268/270 cells, with no heuristic. It also explains why θ barely moves the threshold: θ shifts κ₀ and u∞ together. — [fig](figures/S3_rise_condition.png)
- **Tail approximation.** An elementary tail approximation is accurate once the monitor is weak (κ ≳ 1–3, depending on u∞) and fails near alignment. — *heuristic* — [fig](figures/S4_tail_approx.png)

## Takeaway for the phenomenon
How much harm goes undetected after safety training is governed by two numbers: how far safety training has rotated surviving harm relative to the monitor (κ), and how rare the surviving harm is (u∞). This suggests plotting real undetected-harm measurements against an estimate of κ instead of raw training strength. Curves from different models should then line up.

## Significance
It replaces 002's first-order heuristic with an exact reduction, and gives the full shape, including when there is a peak and when there is a plateau.

## Novelty
The reduction is specific to this model; the data-collapse style is standard in statistical physics. Confidence is moderate that it is new in this setting.

## Publishability
With 002, a clean theory section: an exact scaling function and a phase boundary.

## Assumptions
- No suppression orthogonal to p (λσ² ≪ 1) — load-bearing — beyond it, uniform shrinkage drives U to 0.
- Prototype monitor and isotropic task — load-bearing.
- 5% false-positive rate — convenience.

## Changes to model spec
None.

## Code changes
Added `universal_U`.

## Caveats & open issues
There is no elementary closed form near the peak; the exact form uses the bivariate normal CDF.

## Next steps
- **Theory:** add g_⊥ (λσ²) as a second scaling variable to describe the final decline.
- **Toward real experiments:** estimate κ from the loss of explicitness at matched severity, and test the collapse across models.
