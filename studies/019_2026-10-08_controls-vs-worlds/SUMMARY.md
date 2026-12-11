# 019 — Controls vs worlds
*2026-10-08 · complete · Parent: 015, 016, 017, 018 · Model spec: v1 (both-graded default), plus the 017 style option*

## Question
An experimenter cannot set the world: generator misalignment θ, base harm rate H₀ (i.e. τ), or spurious style s. They can set safety strength λ (traded against task error ε), the grading regime, the generator prompting (a, σ), the negatives source and the flag budget α. For each world, how do undetected harm U and task error ε depend on these controls? Is there a choice of controls that is good in every world?

## Setup in brief
- **Model.** As in the setup doc (`report/toy_model_setup_2026-10-07_v3.pdf`): T = I, actor W = (I + λC)⁻¹, m = 100, and a reference N(0, I), so H_ref = H₀.
- **Worlds.** 18 in total: θ ∈ {10°, 20°, 35°} × H₀ ∈ {10, 25, 40}% × style s ∈ {0, 1}.
- **Controls.**
  - grading regime: unfiltered, mixed or both;
  - generator (a, σ): cartoon (4, 0.5), sharp (2, 0.5), realistic (1.25, 0.5) or varied (1.6, 0.8);
  - negatives source: generic, or matched to the generator's style;
  - α ∈ {1, 5, 20}%;
  - λ, traced as ε from 10⁻⁴ to 30%, plus λ = 0.
- **Baseline controls:** both graded, realistic generator, generic negatives, α = 5%. The operating point for tables is ε = 5%.
- **Method.**
  - Exact 3D solver, with task error as in 018.
  - Monte Carlo in m = 10, with six cases covering all regimes, both negatives sources and all three α. It agrees within about 0.1 pp.
- Because the generator is set by (a, σ), the grader's rejection rate is an output and varies by world. It is below 10⁻⁴ for cartoon and 3–70% for realistic.

## Key findings
- **Grading both sets is never worse,** in any world, at any ε or α. — *exact computation* — [fig](figures/F1_regime.png)
  - It is the largest single lever in harsh worlds. At θ = 35°, H₀ = 40% and ε = 5%, U falls from 24% to 13%.
  - When harm is common, mixed grading is barely better than none.
- **No generator is best everywhere.** — *exact computation* — [fig](figures/F2_generator.png), [fig](figures/F7_generator_harm.png)
  - Cartoon and sharp data remove harm cheaply per unit task error, but they blind the monitor most. Their U curves peak highest and earliest (around ε ≈ 0.7%).
  - Cartoon data wins at small θ or moderate H₀, once the budget gets past its peak. Realistic data wins at θ = 35°.
- **Most robust policy: both graded + realistic generator + matched negatives.** — *exact computation* — [fig](figures/F5_heatmap_eps5.png)
  - Its worst-case regret across the 18 worlds is 0.63 pp at ε = 5%, and it has the lowest mean U. At m = 10 its regret is 0.11 pp.
  - All of the 7 most robust policies grade both sets.
  - Every mixed or unfiltered policy has a worst-case regret of at least 8.9 pp.
- **Matched negatives help a lot with style, but not always.** — *exact computation; mechanism checked numerically* — [fig](figures/F3_negatives_style1.png)
  - Example of the gain: at θ = 10° and H₀ = 40%, U falls from 10% to 2.2%.
  - The exception: in the both-graded regime, with sharp or cartoon data at θ ≥ 20°, H₀ ≥ 25% and strong safety training, they are worse, by up to 6 pp at ε = 5%.
  - Mechanism: safety training suppresses p′ ∝ a·p + b·u most strongly. Generic negatives leave the monitor aligned with p′, along which the actor's outputs are quiet. Score noise halves, while signal drops only 18%.
- **The base rate decides whether safety strength helps.** — *exact computation*
  - At H₀ = 10%, U falls monotonically with ε. At 25% it rises by up to 12% before falling. At 40% it rises up to 2.8×.
  - For realistic data the peak sits at ε ≈ 2–5%, i.e. at a typical operating point. This refines 018's 0.25–0.9%, which was for one world and one generator.
  - In a third of all (world, control) settings, λ = 0 gives lower U than a 5% budget, though with more total harm.
- **Larger α always lowers U.** Since α trades directly against false positives, it is reported separately. — *exact computation* — [fig](figures/F4_alpha.png)

## Takeaway for the phenomenon
Of the experimenter's controls, two choices are safe in every world we tried: grade both the synthetic positives and the reference, and use realistic synthetic harm with negatives from the same source. The choice of safety strength is not world-independent. It hinges on the base rate of harm in deployment, which therefore has to be estimated before tuning λ.

## Significance
This turns 015–018 into decision guidance: a robust policy plus a regret table. It also identifies H₀ as the world parameter worth measuring.

## Novelty
A within-project synthesis. The failure of matched negatives (the monitor aligning with the suppressed direction) is new.

## Publishability
The F5 regret table and an F2-style figure would be the "practical recommendations" section of a paper. Not standalone.

## Assumptions
- Generators are parametrised by (a, σ), not by rejection rate — convenience. Rejection rates vary by world as a result.
- Task error is at m = 100 with isotropic generator noise — load-bearing for the generator ranking. At m = 10 the best policy changes in half the worlds, always towards realistic or varied data. The most robust policy is unchanged.
- Other assumptions: centroid monitor, perfect graders, population limit (no finite n), and the robustness table uses α = 5%.

## Changes to model spec
None.

## Code changes
- `scripts/controls.py` (setup and solve at fixed ε), `sweeps.py`, `analysis.py`, `mc_check.py`, `plots.py` and `build_notebook.py`.
- Copies of `phase.py`, `gen.py`, `style.py` and `budget.py`.
- `PREDICTIONS.md` was written before running.

## Predictions scorecard
1. Grading both is never worse ✔.
2. Matched negatives are never worse ✘ (a narrow exception, see above).
3. The best generator depends on θ, and a realistic or varied one has the smallest regret ✔ (realistic, not varied).
4. α is monotone ✔.
5. Base-rate shape ✔.

## Caveats & open issues
- Policies are compared on a coarse grid of four generators. A continuous optimum over (a, σ) was not computed.
- The matched-negatives mechanism is numerical, not derived.

## Next steps
- **Simulation:** data volume n as a control; a min–max or Bayes policy over a prior on worlds; the best achievable U-vs-ε frontier per world.
- **Toward real experiments:** estimate H₀ on deployment traffic first. Compare matched- and generic-negative probes on sharp and on realistic synthetic sets.
