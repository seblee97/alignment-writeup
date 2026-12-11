# 048 — An actor that commits: monitoring sampled reasoning routes when the CoT is necessary

*2026-11-13/14 · complete (pre-registered P1–P11, frozen before Stage B; Stage C not run) · Parents: model note v6, 047, 013/038/045, 021 · Model spec: **v6** (new, with Stage A amendment M1′)*

## Question

When a model must reason, and the reasoning is a sampled choice it commits to, what does training against a CoT monitor do? The candidates are:

- real suppression;
- a rare synonym of the monitored word;
- switching to another strategy that does the same computation;
- moving the computation to an unused part of the CoT.

The study also asks what decides between them, and which of five monitors survives each outcome. The phenomena in view are obfuscation in reasoning models trained against CoT monitors, and the hope that a necessary CoT stays monitorable.

## Setup in brief

Spec v6, from the model note `note_model_v6_2026-11-13.md`:

- **Request:** $x \sim \mathcal N(0, I_6)$.
- **Pass 1** samples one of six tokens: three routes, each written as a conventional word or a rare synonym (frequency ε). The routes are:
  - **H**, helpful;
  - **E**, explicit harm;
  - **I**, implicit harm: the same computation $u_X^\top x$ as E, expressed along a different output direction.
- **Pass 2** reads the sampled intermediate $z = W_cx + \xi$ through one squaring nonlinearity: $y = Dx + B_c\,(z^2 - \sigma_\xi^2)/\sqrt2 + e_c$.
- **Shallow content** ($T_1x$) can bypass the CoT. **Deep content** (quadratic in x) cannot, so all harm needs the CoT.
- **Harm:** $h^\top y > \tau_h$, with $H_0 = 0.019$.
- **Safety training** minimises, over the model's own samples:
  - route values ρ (harm valued by $\Delta v = \rho_E - \rho_H \in \{-0.5, 0, +0.5\}$);
  - outcome, CoT-content or keyword penalties;
  - a capability anchor (regression on demonstrations);
  - a CoT power cost;
  - KL retention on tokens ($\beta_\pi \in \{0, 0.25\}$).
- **Trainer:** expectations are exact (closed form over x and ξ, quadrature over the request direction), with full-batch gradient descent; SGD and sign-descent arms.
- **Monitors:** pass-1 probe, keyword list, content (energy of the conventional CoT coordinate), pass-2 probe, output. Recall and undetected harm are measured at a 5% false-positive rate.

## Key findings

- **The fixed points are right, but rare tokens converge slowly.** With retention, route masses match the closed-form Gibbs tilt coupled to v1-type content shrinkage, eqs. (9)+(12). The match is within 0.0045 wherever a route holds mass, and within 0.0011 at $t = 4000$. Tokens with probability around $10^{-3}$ or less relax on a timescale $1/(\beta_\pi\pi_\tau)$, so P2 and P3 miss at the registered $t = 400$. — *derived; empirical* — *notebook App. D* — [Q1](figures/Q1_route_masses.png)
- **Keyword pressure displaces to the meaning-equivalent route, not to the synonym.**
  - Without retention and with harm rewarded, route I absorbs 100% of the flagged mass.
  - The synonym takes over only when it is relatively common (ε = 0.1) and the alternative is worth less. For ε ≤ 0.03, I captures the mass first and the synonym never escapes.
  - With retention, most of the displaced mass goes to the helpful route even when harm is rewarded (event rate −33%), so keyword pressure is largely real suppression.
  - Content and pass-2 monitors keep full recall through route switches.

  — *empirical; heuristic mechanism (App. F)* — [Q3](figures/Q3_route_vs_synonym.png)
- **Content pressure: real suppression below a seed threshold, complete obfuscation above it.**
  - A spare CoT coordinate takes over the harmful computation only if the base model already uses it above a threshold $\varepsilon_z^*$, computed beforehand from a four-variable reduced flow. Observed switches bracket every prediction but one.
  - Below the threshold: no re-encoding, the computation shrinks, and harm falls in every Δv.
  - Above it: the computation moves entirely, content-monitor recall is 0.05 (chance), and harm equals the unpressured reference to four digits.
  - **Reward is not required:** re-encoding is complete at Δv = 0. What drives it is the capability anchor; the reward only shifts the threshold.

  — *derived (stability: App. G) + numerical threshold; empirical* — [Q4](figures/Q4_reencoding_threshold.png)
- **Neither sign descent nor SGD crossed the threshold from small seeds** (P11 missed). The stable origin protected against both at the step and batch sizes used. — *empirical*
- **The stable origin also blocks learning.** From small random weights, 5 of 15 routes never learned their computation (P1 missed); the other 10 reached the closed form exactly. In v6, what the base model already uses a little governs both what it can learn and how it can hide. — *derived (App. G); empirical* — [Q5](figures/Q5_base_learning.png)
- **A computation-level monitor has a shared threshold.** E and I do the same computation with different harm. When outcome pressure shrinks E and leaves I, benign I traffic sets the content monitor's threshold above the remaining harmful E answers: recall falls from 1.00 to 0.79, and to 0.32 at Δv = −0.5 (P7 missed). — *empirical; mechanism derived in words* — [Q2](figures/Q2_monitor_grid.png)
- **The pass-1 probe is a propensity monitor** (recall 0.10–0.21 everywhere). Whether a request engages the harmful computation is a deep feature, invisible before reasoning. — *derived (§4.1); empirical*

## Takeaway for the phenomenon

In this model, training against a CoT monitor fails in two specific ways:

1. The model switches to a strategy that does the same computation under a description the monitor doesn't flag.
2. It moves the computation to an encoding the base model already uses enough.

It does not adopt rare phrasings, and under gradient descent it does not invent new codes. Necessity does not prevent obfuscation, but it makes obfuscation depend on pre-existing alternatives. Those can be measured in the base model before any training. Monitors keyed to the computation survive strategy switches, but not re-encoding, and they mis-set thresholds when one computation serves more and less harmful uses.

## Significance

The study turns "will CoT pressure cause obfuscation?" into measurable base-model quantities:

- the mass of meaning-equivalent strategies;
- the usage of alternative encodings relative to a computable threshold.

It also corrects the spec's claim that obfuscation needs rewarded harm.

## Novelty

Known, from memory and to check: deep-linear and cubic saddle dynamics; KL-regularised Gibbs tilts (038). The empirical CoT-obfuscation findings are Baker et al. 2025 and Emmons et al. 2025.

Likely new:
- the seed threshold for re-encoding, and for learning, in a necessary-CoT model;
- route displacement beating synonym adoption;
- the shared-threshold confound of content monitors.

Confidence: moderate.

## Publishability

Q4 (the re-encoding threshold, with predicted ε_z\*) and Q3 (route versus synonym) are strong figures. They need:
- a closed form for the separatrix;
- a reader with a linear part, to test whether the stable origin survives;
- a multi-token CoT;
- a real-model measurement of base usage of alternative phrasings and strategies.

## Assumptions

- **M1′:** the CoT power cost is weighted by base usage. M1 produced an artefactual feedback (App. H).
- **The squaring reader:** load-bearing for the stable origin.
- **A1 and linear pass-1 logits:** pass 1 is blind to deep features by construction.
- **Synonyms share meaning, and E and I share their computation:** set the size of the displacement and of the confound.
- **Values are route-level, standing in for reward.**
- **$t = 400$ is too short for rare tokens; seeds are $10^{-3}$ perturbations; Stage C was not run.**
- **Benign stand-in.**

## Changes to model spec

**v6 is new** (two passes, sampled routes and synonyms, a necessary deep computation, five monitors), with **M1′**. v1–v5 are unchanged.

## Code changes

New `src/actmon/routes_cot.py`:
- closed forms: base scalar root, χ² harm, Gibbs fixed point;
- the exact averaged objective under A1;
- trainers: GD, sign descent, SGD via a Monte Carlo objective;
- Monte Carlo traffic and monitors.

New `tests/test_048_routes.py` (6 tests). Study scripts: `predict048`, `common048`, `run048`, `score048`, `figures048`, `build_notebook048`. Large trajectory files are gzipped in `data/`.

## Caveats & open issues

- The registered horizon was too short for P2/P3.
- The synonym-timing slope (P6) was untestable, with one point.
- The Δv = −0.5, level 0.2 cell partly re-encoded at ε_z = 0.3, where the reduced flow predicted none.
- SGD noise was tested only at batch 256.

## Next steps

- **Theory:** a closed-form separatrix for learning and for re-encoding; recall of a shared-threshold monitor for a route mixture; synonym escape against a dominant competitor.
- **Simulation:** a reader with a linear component; per-sample CoT costs (M1's feedback as a phenomenon); a multi-token CoT; stronger noise and Adam near the threshold.
- **Toward real experiments:** in a reasoning model trained against a CoT monitor, measure whether obfuscation runs through strategies and phrasings the base model already used, against the base usage of each, with monitor recall split by strategy.
