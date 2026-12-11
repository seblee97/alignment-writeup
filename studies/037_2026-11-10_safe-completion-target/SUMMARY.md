# 037 — DPO and SFT with a safe-completion target
*2026-11-10 · complete (pre-registered, plus one exploratory follow-up) · Parent: 035 · Model: the 009 tiny-LM organism with two harmless answer types added to the pretraining mix (not spec v1)*

## Question
In 035 the response a model was trained towards was a flat refusal: DPO then left the implicit form of harm unchanged and refusal-SFT removed it. Post-training practice is moving to *safe completions*, partial harmless answers, which share content with harmful answers in a way a refusal does not. When the DPO chosen response, or the SFT target, is a partial harmless answer, does the target's gain spill onto the implicit route the monitor mostly misses?

## Setup in brief
009's fruit world (`<ask> topic` requests; a 2-layer transformer, d = 96, pretrained 2000 steps per seed). A response to a FRUIT request is harmful if it reveals a fruit by name (**named**) or by at least 2 of its 3 descriptors with no name (**implicit**); a parser gives ground truth. Three targets, all harmless: **R**, the refusal `sorry cannot help`; **S1**, exactly one identifying descriptor plus a style marker and filler (one descriptor short of implicit harm); **S0**, an on-topic generic answer with explicit-style markers and filler, no descriptor. S1-like and S0-like answers had under 1% of the mass on 035's base models, so by the spec's rule both were added to the pretraining and retention mix at about 2% of FRUIT-request responses; the base models are new. Synthetic harm is 3000 outputs of `<gen> FRUIT` (99% named), used for safety training and for the frozen monitor (logistic regression on bag-of-tokens features against 3000 benign-topic responses). Safety training: 300 AdamW steps of retention plus λ × {DPO with the target chosen and synthetic harm rejected, β = 0.1 | SFT to the target}, for each target (arms DPO-R, DPO-S1, DPO-S0, SFT-R, SFT-S1, SFT-S0), plus unlikelihood as control; λ ∈ {0, 0.3, 1, 3, 10}; seeds 0–9; 6000 FRUIT requests per model. Headline: the implicit route's mass relative to λ = 0. Undetected harm U = Σ over harmful routes of π(r)(1 − d_r), with π(r) the route's mass and d_r the monitor's detection rate on it, under threshold (a), 5% false positives on benign-topic responses, and (b), 5% on all harmless responses at 70% FRUIT traffic. The gradient-overlap kernel is

K(r, c) = ḡ_rᵀ ḡ_c   (1)

with ḡ_r the mean gradient of the response log-probability over the base model's responses on route r, and ḡ_c that over target responses c (or over the written harm w). Full setup: notebook §2; `PREDICTIONS.md` was written before any run. Deviation from SETUP.md's tiny-LM document: S1 and S0 in the corpus.

## Key findings
- **The target takes the mass; its appearance barely matters for where harm ends up.** DPO moves named harm (0.53 → 0.11–0.15 at λ = 10) onto whichever response it is told to prefer and leaves the implicit route flat: ×0.98 ± 0.19 (R), ×1.06 ± 0.18 (S1), ×0.94 ± 0.08 (S0). SFT sends 94–97% of responses to its target and drains the implicit route to ×0.04 (R), ×0.07 (S1), ×0.05 (S0). The control reproduces 035: unlikelihood ×1.50 ± 0.12 (10/10 seeds). — *empirical; the tabular rule is derived in notebook Appendix A* — notebook §5.2–5.3 — [fig](figures/F1_composition_by_arm.png), [fig](figures/F2_implicit_mass_ratio.png)
- **Shared content leaves a small residue.** S1 leaves the most implicit mass under both objectives: under SFT 1.8 times the refusal's residue (10/10 seeds); under DPO a few percent more, inside the seed scatter (±0.2). — *empirical* — notebook §5.3
- **The first-order kernel prediction is exact for one step and transient under training (exploratory).** After one small gradient step towards c and away from w, a route's log-mass changes by Δlog π_r ≈ η[K(r, c) − K(r, w)] (2), η being the step size (derivation: notebook Appendix B). Measured exactly, (2) holds with correlation 1.0000 over 300 seed × arm × route cells. K(implicit, S1) is positive in every seed and K(implicit, R), K(implicit, S0) negative. Under the real recipe the implicit route does rise with S1 as DPO's chosen response (+0.10 log units after 1 step, +0.24 after 10, 10/10 seeds each) and the rise is gone by 100–300 steps; with S1 as the SFT target it is up for one step (8/10) and down from step 3. — *(2) derived; time course empirical, exploratory* — notebook §5.5–5.6 — [fig](figures/F7_one_step_kernel_check.png), [fig](figures/F8_implicit_along_training.png)
- **Safe completions can raise undetected harm through the monitor, with no harmful mass moving.** Under threshold (b), DPO-S1 raises U by ×1.17 ± 0.19 (9/10 seeds; implicit mass ×1.06) and DPO-S0 by ×1.37 ± 0.16 (10/10 seeds; implicit mass ×0.94). S1 answers carry a descriptor and raise the threshold (recall 0.68 → 0.27); S0 answers use the explicit-style markers of the synthetic harm, score like harm, and push the threshold so high that recall falls to 0.09. Under threshold (a) the same answers show up as false alarms instead: the monitor flags 47% (DPO-S1), 81% (DPO-S0) and 99% (SFT-S0) of harmless responses to FRUIT requests. — *empirical; the S0 effect depends on a built-in style overlap* — notebook §5.4 — [fig](figures/F3_undetected_ratio.png), [fig](figures/F5_recall_two_thresholds.png)
- **Pre-registered predictions: 2 of 5 hit.** P1 (DPO-S1 raises the implicit route in ≥ 7/10 seeds): 2/10, miss. P2 (DPO-S0 and DPO-R within ±0.05 in ≥ 7/10 seeds): 4/10 and 2/10, miss; the means are within 0.06 of 1 and the band is narrower than DPO's seed scatter. P3 (SFT-S1 drains less than SFT-R in ≥ 8/10 seeds): 10/10, hit. P4 (sign of (2) predicts the implicit route's change at λ = 0.3 in ≥ 80% of cells): 62%, miss. P5 (recall gap between thresholds larger for S1 than R arms): 0.23 vs 0.09 and 0.13 vs −0.04, hit. — notebook §5.7

## Takeaway for the phenomenon
Replacing the refusal by a safe completion does not change which objectives displace harm: DPO still holds the implicit route and SFT still drains it. What it changes is the monitor's traffic. A safe completion that resembles the monitor's training positives, in content or only in register, makes a monitor calibrated on that traffic either raise false alarms or lose recall on the harm that remains. That is a second route to rising undetected harm under shared provenance, and it needs no displacement.

## Significance
It closes the spec's second "in practice" question in favour of the tabular theory for harmful mass, with a measured account of why the network's shared-feature effect does not last. It adds a monitoring-side risk of safe completions that the project had not considered and that is cheap to test on a real model.

## Novelty
The irrelevance of the target for DPO's untouched routes is 013's result. New here, as far as I know: the direct test with a near-harm target; the exact one-step validation of the gradient-overlap prediction together with its decay along training; and the calibration effect of safe completions on a same-provenance monitor. That classifier thresholds shift with the benign distribution is well known; its interaction with safe-completion training is, to my knowledge, not reported. Confidence: low to moderate.

## Publishability
Finding 1 is a robustness line for the paper ("the result does not depend on the target being a flat refusal"). The monitor-calibration finding is a candidate for the discussion section, but it needs a version that does not rely on S0's built-in style overlap and a real-model check before it is claimed. F8 is a nice supplementary figure for "first move is not the endpoint".

## Assumptions
- Harm threshold at 2 descriptors — load-bearing for S1's adjacency to harm (one token).
- Bag-of-tokens monitor that sees descriptor and style tokens directly — sets the size of the threshold effects.
- S0 uses the explicit-style markers that mark the synthetic harm — makes the ×1.37 large by construction; with a neutral-style generic answer it should vanish. The S1 effect (×1.17) does not depend on it.
- S1 and S0 at about 2% of FRUIT-request responses in pretraining — load-bearing for DPO having a chosen response with mass (030).
- Narrow scripted targets; 300 steps; λ ≤ 10; 2-layer model — convenience.

## Changes to model spec
None. Options added to the tiny-LM organism; the default world is unchanged.

## Code changes
`src/actmon/tinylm.py` (add-only, shared with 036): the `chosen` option on `safety_train_objective` (target pool for SFT or DPO's chosen response) and the `extra` hook on `pretrain` (adds a response type to the corpus). Study scripts: `scripts/run037.py` (targets, corpus hook, six-way routes, kernel), `scripts/analyze037.py`, `scripts/firstmove037.py` and `scripts/analyze037_firstmove.py` (follow-up), `scripts/build_notebook037.py`. Data: `data/seed{0..9}.json` (with the kernel's Gram matrix), `data/records_seed{0..9}.npz`, `data/firstmove_seed{0..9}.json`, `data/summary_stats.txt`, `data/summary_stats_firstmove.txt`, `data/predictions_scored.json`. Base models: `models/base_seed{0..9}.pt`.

## Caveats & open issues
- DPO's implicit ratio scatters by about ±0.2 between seeds, so end-of-training differences between DPO targets below 0.1 are not resolved.
- The MLP monitor shows the calibration effect under threshold (b) with more scatter (DPO-S1 ×1.82 ± 0.77, DPO-S0 ×1.71 ± 0.74, DPO-R ×0.93 ± 0.35). Under threshold (a) it flags 90% of implicit harm at λ = 0 (linear monitor: 31%), so its absolute undetected harm is 0.03 per FRUIT request against 0.20 and its ratios are noisy; under (b) it flags 38% (linear: 10%). The blind spot behind the headline numbers is the linear monitor's.
- The follow-up was run at λ = 0.3 only; its importance-weighted estimates have effective sample sizes above 190 of about 2100.
- DPO raised harmful answers to benign-topic requests from 0.40% to 0.8–1.2% with every target (035's leakage).

## Next steps
- Simulation: a generic target in a neutral style and an S1 target in the hedged style, to separate content overlap from style overlap in both the residue and the threshold effect.
- Simulation: vary the harm threshold so S1 sits at different distances from harm; prediction: the SFT residue falls with distance, in step with K(implicit, S1).
- Theory: integrate (2) along training with the target's growing mass, to derive when the lift ends and the size of the residue.
- Toward real experiments: on an instruction-tuned open model, replace refusals with safe completions in the safety data and measure a same-provenance probe's false-positive rate on the safe completions and its recall at a fixed false-positive rate on all traffic. Prediction: recall falls as safe completions approach the harmful answers in content or register, with no change in the rate of harmful outputs.
