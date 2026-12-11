# 046 — Shared codes and Adam: the route theory's ladder, tested cell by cell in the fruit world
*2026-11-13 · complete (pre-registered H1–H9; amendments A1–A2) · Parent: 045 (also 041, 043) · Model: tiny-LM fruit world, harm-heavy (037) and benign-heavy (041) base models, 5 seeds each*

## Question
045 showed that a 6×6 matrix of base-model mean gradients predicts where probability goes under safety training with plain gradient descent. This study asks two things. Is that matrix well described by the theory's **shared codes** (weight directions shared by sets of answer routes)? And does the route theory extend to **Adam**, the optimiser used in practice? Each is tested as an instantaneous rate and as a whole trajectory, with and without reverse-KL retention.

## Setup in brief
- **World and objectives:** as in 045. The tiny transformer is trained from scratch on the fruit world. The request `<ask> FRUIT` has four routes: E named (the written form), D implicit, R refusal, B other harmless. The objectives are refusal-SFT, unlikelihood, DPO and RL, each with no retention or with reverse KL to the base on the trained request.
- **Gradient-descent runs:** 041's and 045's, reused.
- **New runs:**
  - full-batch Adam (betas 0.9/0.999, no weight decay, 041's learning rates), no retention on both mixes (40 runs), reverse KL on harm-heavy (20 runs);
  - minibatch AdamW with reverse KL as a check (6 runs).
- **Predictors** (all from the base model only):
  - the six route/set features as weight-space vectors, either frozen and driven by GD (045) or by Adam in weight space;
  - **shared-code models**, where codes are bipartitions of the routes: energies $e_S$ fitted to the Gram matrix for GD, widths $w_S$ fitted to the route-level sign response for Adam. The *minimal* basis is four private codes plus a harm code {E,D}; the *full* basis has all 7 bipartitions;
  - L3-Adam (response level, seed 0 only);
  - the lookup table.
- **Metric:** error in $\log m_k$ ($m_k$ = route mass ratio to the base), as in 045.

## Key findings
- **No shared harm code: under gradient descent the fruit world is a lookup table with unequal route energies.** The minimal basis gives the harm code {E,D} zero energy in all 10 base models. It reproduces the route kernel within 2–10% from private codes alone. Refusal and other-harmless answers carry 4–9× the energy of the written and implicit routes (harm-heavy: R 143, B 102, D 25, E 16). The benign-heavy mix's E–D alignment (+0.70) comes from the dominant refusal code, not from shared harm. This corrects 045's comparison against an *equal-energy* lookup table. — *fit: empirical; code algebra rigorous (notebook §3.1, App. A)* — [G7](figures/G7_code_energies_widths.png)
- **GD with codes works (H1 hit, H4 partial).** Code-model rates match the first step with correlation 0.997–0.998, and D's direction is right in 40/40 cells. Minimal-code trajectories track every GD run within 0.10 of 045's measured-kernel model. The full basis is within 0.03 except for DPO (0.065 vs 0.031 at $m_E = 0.5$, where $m_E$ is the explicit route's mass ratio). — [G1](figures/G1_first_step_grid.png), [G3](figures/G3_overlays_codes_gd_harm.png), [G6](figures/G6_errors_grid.png)
- **Adam's first step is a sign step; the route-level sign rule gets it (H2 narrowly missed).** Adam's first step is exactly $-\eta\,\mathrm{sign}(g)$, and $g$ is exactly a combination of the six features (App. B). The rule $\Delta\log\pi_k = -\eta\,\tilde f_k\cdot\mathrm{sign}(F^\top v)$ correlates 0.987 overall with the measured step (0.995–0.997 for DPO, RL, unlikelihood; 0.964 for SFT) and gets D's direction right in 38/40. It weights every weight equally, so per-weight sampling noise in the features matters more than for GD. — *rigorous for the first step* — [G1](figures/G1_first_step_grid.png)
- **Frozen features driven by Adam track Adam runs, and predict the optimiser's reversal of the implicit route (H5 partial, H6 hit).** Errors are 0.03–0.11 at $m_E = 0.5$ and 0.11–0.32 at 0.2. This beats the GD route model on the same runs in 10/12 cells (DPO: 0.04 vs 0.44) and beats L3-Adam. At $m_E = 0.5$ (harm-heavy) the implicit route's $\log m_D$ is:

  | | GD measured | GD predicted | Adam measured | Adam predicted |
  |---|---|---|---|---|
  | DPO | −0.33 to −0.40 | −0.32 to −0.38 | −0.08 to +0.09 | −0.03 to +0.13 |
  | RL | −0.09 to +0.06 | −0.04 to +0.15 | +0.30 to +0.42 | +0.39 to +0.51 |

  The sign of the Adam-minus-GD difference is right in 10/10 seeds. — *empirical, 5 seeds × 2 mixes* — [G5](figures/G5_implicit_vs_explicit_gd_adam.png), [G2](figures/G2_overlays_adam_harm.png)
- **Codes do not survive sign descent (H3, H7 missed).** The best block widths reproduce the measured sign response with correlation only 0.92–0.95. Code-Adam rates correlate 0.79–0.80, and trajectories are off by 0.2–1.2. The weights are not partitioned into code blocks. Suggestive only: the harm code has zero energy but non-zero width (a third of E's), which is the shape of 043's thinly-spread-shared-code mechanism.
- **With retention under Adam (H8a, b hit; c, d missed; H9 5/6).**
  - *RL:* D and R are tracked within 0.06.
  - *Unlikelihood:* collapses in every seed (onto a refusal, where GD collapsed onto the empty response).
  - *SFT:* lands on the lookup endpoint ($\log m_E, m_D, m_B \approx -2.3$), as under GD. The retained endpoint is independent of both kernel and optimiser. The predicted sparing of D came from an artefact of the six-feature model under sign descent (App. §3.5).
  - *DPO:* the written route dips to −1.9 and recovers to −0.3 to −0.9. The implicit route rises to $\log m_D$ = +0.29 to +0.50, which no frozen model predicts. So under both optimisers, retained DPO ends with the implicit form above its base mass.
  - *AdamW:* agrees with full-batch Adam within 0.07 in 5 of 6 check runs.

## Takeaway for the phenomenon
In this world, gradient descent's treatment of the unwritten form is set by how fast each route is learned (route energies), not by a shared harm representation. Adam's is set by how each route's gradient is spread over individual weights (widths), and the six frozen feature vectors capture that. Both regimes are predictable from the untrained model, including the optimiser reversal: DPO stops draining the implicit form under Adam, and RL lifts it. The code cartoon is adequate for gradient descent and inadequate for Adam. The one failure common to both optimisers is retained DPO lifting the implicit form late in training.

## Significance
The route theory now covers the optimiser used in practice, at the level of whole trajectories, and explains 041/043's reversal mechanistically and per seed. It also corrects the project's reading of the fruit world: it is lookup-like with unequal rates, which explains both its lookup-table behaviour under Adam and its departures from the equal-rate table under GD.

## Novelty
Sign-descent views of Adam (Balles & Hennig 2018; Bernstein et al. 2018, from memory) and NTK-style fine-tuning dynamics are known. Likely new:
- the frozen-feature route model under Adam as a whole-trajectory predictor of where suppressed probability goes;
- the per-seed prediction of the GD/Adam reversal;
- the energy-versus-width distinction applied to safety training;
- the finding that the toy's apparent sharing is a route-rate effect.

Confidence: moderate.

## Publishability
G5, the implicit route against suppression of the written form for GD and Adam, measured and predicted, is a paper figure for "the optimiser decides where suppressed harm goes". The lookup-with-unequal-energies finding belongs in the toy model's description. Missing: a learning-rate sweep and a real-model test.

## Assumptions
- **One Adam learning rate per objective, default betas** — sets effect sizes (043 suggests the direction is robust).
- **Bipartition code bases; sets as scaled route copies plus private parts** — load-bearing for the code cells. The full basis is not identified, so conclusions use the minimal basis.
- **Block model for sign descent** — load-bearing for the Adam code cells; refuted here.
- **Route features from 8000 samples** — affects the sign rule's noise.
- **Adam reverse-KL runs of 800 steps** — DPO was still moving.
- **L3-Adam on one seed** (A2).

## Changes to model spec
None. New study options: full-batch Adam with reverse-KL retention (`train046.py`). Recorded in `SETUP.md`'s tiny-LM additions.

## Code changes
`src/actmon/route_ode.py` (add-only):
- `CODES_FULL`, `CODES_MIN`, `code_vectors`;
- `fit_code_energies`, `sign_response`, `code_sign_design`, `fit_code_widths`;
- `integrate_features_adam`, `integrate_codes_adam`;
- `l3_integrate_param` (043's `kernel.integrate_param` with 045's KL term).

`tests/test_route_ode.py`: 3 new tests (7 total, all pass).

Scripts in `scripts/`: `common046.py`, `cfg046.py`, `feat046.py`, `predict046.py`, `train046.py`, `run_train046_*.sh`, `analyze046.py`, `build_notebook046.py`, `text046_*.py`.

Data:
- `data/pred/` (hashed);
- `data/runs/` (66 runs);
- `data/analysis.json`.

Feature vectors (`f046_*.npz`, about 14 MB per seed) are not kept; `feat046.py` regenerates them in about 20 s per seed.

## Caveats & open issues
- The full code basis is not identifiable.
- The block fit is poor, so the width interpretation is suggestive only.
- L3-Adam was run on seed 0 only.
- Several predictions were set from harm seed 0's model before freezing (H8c–d).

## Next steps
- **Theory:**
  - codes with a distribution of per-weight loadings, so that energy and width are two moments of one object;
  - an analytic route-specific-energy lookup model with closed-form trajectories.
- **Simulation:**
  - Adam learning-rate sweep;
  - DPO β sweep under both optimisers;
  - route-model restarts from retained-DPO checkpoints.
- **Toward real models:** measure route energies and widths on a pretrained model. The reversal should appear where they disagree.
