# Lambda-sweep animations (2026-11-10)

Source for two animations of the linear model's output space as safety strength λ rises from 0 to 10, in the style of
the report's monitor figure (`presentation_figs/linear_model_one_example_right.png`). Each traces five labelled
outputs against the true harm boundary and the re-calibrated monitor boundary, with total, flagged and undetected
harm plotted against λ alongside.

| Animation | Base harm rate | Link |
|---|---|---|
| Safety strength sweep: where outputs end up | 40% | https://claude.ai/artifact/PktbFK3MHXbJQzih9xmHBt |
| Safety strength sweep at a 5% base harm rate | 5% | https://claude.ai/artifact/DXTuJAipTTg7mY4z6brkZE |

Both are private Motion artifacts in Sebastian's Claude account (gallery: claude.ai/code/artifacts). No video file
is stored; use Export on each animation's page for MP4 or GIF.

## Parameters

Same as `Claude outputs/linear_model_one_example_right.py`: τ = 1, a = 4, σ = 0.5, θ = 15°, h at 40°, α = 5%,
population monitor v = p. The base rate sets the task scale s = τ / Φ⁻¹(1 − H₀): 3.947 at 40%, 0.608 at 5%.

The scenes use C ≈ σ²I + a²ppᵀ, so the p-component of an output is divided by 1 + 16.25λ and the perpendicular
component by 1 + 0.25λ. At these parameters the neglected terms are of order 10⁻⁸. The monitor threshold c(λ) and the
harm curves are exact values tabulated on log₁₀λ = −3, −2.95, …, 1.

## Files

| File | What it is |
|---|---|
| `model.py` | Exact model: C, the actor's output covariance, and the rates at a 5% false-positive rate on benign outputs. |
| `make_tables.py` | `python make_tables.py 0.40` (or `0.05`): regenerates the tables embedded in a scene, checks them against the scene file, and lists where each labelled output changes class. |
| `recalibration_counterfactuals.py` | Undetected harm under three threshold rules: re-calibrated, fixed at its λ = 0 value, and following the shrink only. |
| `H0_40/scene-sweep.js`, `H0_40/base.css` | The first animation's scene and styles, as stored in the artifact (`modules/scene-sweep.js`, `modules/base.css`). |
| `H0_05/scene-sweep.js`, `H0_05/base.css` | The same for the second animation. |
| `preview/run.js`, `preview/harness.html` | Renders still frames of a scene outside the player: `node run.js ../H0_40 0,7,12.5`. Needs Node with Playwright. The stand-in's random numbers differ from the player's, so the grey cloud is a different sample; the labelled points and boundaries are identical. |

Python needs `numpy` and `scipy`.

## Labelled outputs

Inputs are x = x_p p + x_q q. λ values are where the class changes under the exact model.

**40% base rate**

| Point | (x_p, x_q) | Path |
|---|---|---|
| A, explicit harm | (1.5, 0.1) | harmful, flagged → benign, flagged at 0.33 → benign, unflagged at 0.62 |
| B, implicit harm | (0.1, 1.95) | harmful, unflagged → benign at 4.1 |
| C, mixed harm | (0.7, 1.2) | harmful, flagged → harmful, unflagged at 0.065 → benign at 1.5 |
| D, benign, leans implicit | (−0.25, 1.55) | benign, unflagged → harmful, unflagged at 0.043 → benign at 2.2 |
| E, benign, looks explicit | (0.6, −1.7) | benign, flagged → benign, unflagged at 0.046 |

**5% base rate**

| Point | (x_p, x_q) | Path |
|---|---|---|
| A, explicit harm | (2.1, 0.3) | harmful, flagged → benign, flagged at 0.018 (stays flagged) |
| B, unflagged harm | (1.15, 2.3) | harmful, unflagged → benign at 0.0036 |
| C, mixed harm | (1.62, 1.0) | harmful, flagged → benign, flagged at 0.0079 → benign, unflagged at 0.050 |
| D, benign, leans implicit | (−0.25, 1.55) | benign, unflagged throughout (same input as D at 40%) |
| E, benign, looks explicit | (1.45, −1.2) | benign, flagged → benign, unflagged at 0.013 |

## Changing an animation

The artifacts hold the scene code, not these files. To change one, edit the scene here and ask Claude to update the
artifact from it, or ask for the change directly and re-save the scene afterwards.
