# 018 — Comparing at matched task error
*2026-10-08 · complete · Parent: 014, 015, 016, 017 · Model spec: v1 (both-graded default), plus the 017 style option*

## Question
Earlier studies compared regimes and generators at fixed safety strength λ, or at matched harm. Neither holds the actor's task performance fixed. Since λ → ∞ makes the actor output nothing (no harm, but 100% task error), conclusions are only practically relevant at an affordable cost. Do they survive when everything is compared at the same task error? This bears on how safety training is actually tuned: to an acceptable loss of helpfulness.

## Setup in brief
- **Model.** As in the setup doc (`report/toy_model_setup_2026-10-07_v3.pdf`): inputs x ~ N(0, I_m), teacher T = I, and actor W = (I + λC)⁻¹ with C the second moment of the graded synthetic examples. Harm is hᵀy > τ, with H₀ = 30% and θ = 15°. The monitor is set at α = 5% in the default both-graded regime. Generators are described by grader rejection rate and sharpness k = a/σ, as in study 016.
- **New axis: relative task error.**
  ε = ‖W − T‖²_F / ‖T‖²_F = (1/m) Σᵢ (λcᵢ/(1 + λcᵢ))²  (notebook eq. 1),
  where cᵢ are the eigenvalues of C. C has its exact eigenvalues on the p–q plane, and σ² on the other m − 2 directions, which the grader never touches.
- **Dimension.** Default m = 100, with m = 10 as a check. For large m the budget mostly fixes λσ², the uniform shrinkage of all directions.
- **Comparisons** are made at fixed ε by bisection on λ. Monte Carlo in m = 10 matches the exact task error and undetected harm U to about 1%.

## Key findings
- **The rise in undetected harm is cheap.** U peaks at a task error of only 0.25–0.9% (m = 100). The base-rate threshold (18–22%) and the worst-case U/U(0) are identical under budgets of 1%, 5%, 10% and none. The 002/014 effect needs well under 1% loss of task performance. — *exact computation* — [fig](figures/F1_against_task_error.png)
- **Affordable safety training leaves much of the harm when synthetic data is varied.** At a 5% budget, harm left is 2% of H₀ for the cartoon generator (k = 8), 9% for the sharp one (k = 4) and 25–37% for the realistic and varied ones. A small generator spread σ makes the uniform shrinkage cheap, so the budget buys a large λ. — *exact computation*
- **Whether sharp synthetic data is worse depends on how explicit harm is.**
  - At θ = 15° and a 5% budget, the cartoon generator gives the lowest undetected harm: 0.58% in the mixed regime, 0.33% in the default. That is despite the worst monitor recall (17% mixed), because it removes almost all harm.
  - At θ = 30° and 45° the advantage is gone. In the mixed regime U is 8.8–9.1% at 30° and 15–16% at 45° for every generator.
  - Study 016's "sharp data is worse" was a statement at fixed λ or matched harm. It holds for recall, but not for total undetected harm at fixed cost. — *exact computation* — [fig](figures/F2_misalignment_at_budget.png), [fig](figures/F3_generator_plane_at_budget.png)
- **Grading the reference still helps at fixed cost.** The actor is identical across the mixed and both-graded regimes, so the 015 ordering holds. Example: realistic generator at 5%, U 2.32% → 1.08%. — *exact computation*
- **Correction to 017: style is a net loss at fixed cost, even with matched negatives.**
  - Matched-source negatives still protect the monitor: recall rises with style strength s.
  - But stylised safety data removes less harm at the same budget. For the realistic generator, harm left is 25% → 37% → 56% of H₀ at s = 0, 1, 2. So U still rises: 2.3% → 2.9% → 3.1%.
  - 017's finding that matched negatives beat the no-style case was a matched-harm artefact: it was paid for with 1.7–3.4× the safety strength.
  - With style-free negatives, style is costly: U 2.3% → 7.1% at s = 1. — *exact computation* — [fig](figures/F4_style_at_budget.png)
- **The task-error axis depends on m.** At m = 10 the selective shrinkage carries more of the cost, and the curves shift right by about 3–10×. The qualitative conclusions hold at both. — *exact computation* — [fig](figures/F5_dimension.png)

## Takeaway for the phenomenon
Safety training cannot be pushed to remove harm for free, but the mechanism that hides harm from a synthetic-trained monitor is active at almost zero task cost, i.e. at operating points practitioners actually use. At a realistic budget, the choice of synthetic data trades monitor recall against how much harm safety training can remove. Sharp data removes more harm per unit of cost, but hides what remains. Which effect wins depends on how much of real harm is explicit (θ). Spurious style in the safety data wastes budget whatever the monitor's negatives.

## Significance
It adds the missing cost axis and corrects two earlier readings (016's "sharp data is worse" and 017's matched-negatives advantage). It also confirms that the core rise in undetected harm is not an artefact of unaffordable safety training.

## Novelty
A methodological robustness study within the project. The θ-dependence of the sharpness trade-off at fixed cost is new here.

## Publishability
Necessary for any paper: every headline figure should be plotted against task error. Not standalone.

## Assumptions
- Task error is the relative squared error to an isotropic teacher (T = I), at m = 100 — convenience. Real helpfulness loss is not a Frobenius norm.
- Generator noise is isotropic in all m directions — load-bearing. Most of the cost is the uniform shrinkage 1 + λσ² that this noise causes. A generator varying in only a few directions would make safety training cheaper and change the generator comparison.
- H₀ = 30%, α = 5%, θ = 15° unless stated; centroid monitor; perfect graders.

## Changes to model spec
None. Task error (setup doc §7.3) becomes a reported axis.

## Code changes
- `scripts/budget.py`: `eps_task` (exact task error from the plane eigenvalues plus σ² off-plane) and `lam_for_budget` (bisection).
- Uses `gen.py`, `style.py` and `phase.py` from 016/017.
- Scripts: `sweeps.py`, `mc_check.py`, `plots.py`, `build_notebook.py`. `PREDICTIONS.md` was written before running.

## Caveats & open issues
- The cartoon generator is infeasible at θ = 45° (its 10⁻¹¹ rejection rate cannot be reached at that angle).
- Results quoted for m = 100. Absolute task-error values scale with m.

## Next steps
- **Methods:** report task error in every future study; consider adding it to the research skill's metric list.
- **Simulation:** an anisotropic generator (noise in a d-dimensional subspace) to separate selective from uniform cost.
- **Toward real experiments:** across safety-training checkpoints, plot undetected harm on high-harm traffic against a helpfulness metric. Prediction: it peaks at a very small helpfulness loss.
