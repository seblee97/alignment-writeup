# 043 — The optimiser as part of the kernel: why Adam spares the unwritten form
*2026-11-11/12 · complete (pre-registered; H1–H5 checked on one smoke seed before freezing; Stage D amended twice, see PREDICTIONS.md) · Parents: 041, 040 · Tiny-LM fruit world (seeds 5–9) and SmolLM2-360M-Instruct (040's setup); theory item D10 of the 041 spec*

## Question
Study 041 found that plain gradient descent transfers suppression of the written form of a harm (naming the fruit) to the unwritten implicit form, as the base model's kernel predicts, while AdamW spares the implicit form under DPO and raises it under RL. Which part of AdamW does this — momentum, per-weight normalisation or minibatch noise? Can the theory be extended to adaptive optimisers, and can it predict each optimiser's path? When frozen-kernel predictions fail late in training, is the kernel changing or the optimiser mis-modelled? Does the difference appear on a pretrained model?

## Setup in brief
041's fruit world (2-layer transformer, 243k weights, 037's base models; routes named E, implicit D, refusal R, other harmless B on `<ask> FRUIT`), no retention. Objectives: refusal-SFT ($-\overline{\log\pi(c)}$ over 128 refusals), DPO (refusal vs written response, $\beta_D = 0.1$), RL ($r = -\mathbb 1[\text{named}]$, REINFORCE). Five optimisers, the only factor varied: plain GD, SGD+momentum (0.9, same $\eta/(1-\beta)$), signSGD, full-batch Adam (both at AdamW's learning rate), minibatch AdamW. Headline: the implicit route's mass ratio $m_D = \pi(D)/\pi^0(D)$ at milestones of the explicit route's $m_E$. Predictors from the base model only: the frozen-kernel (tangent) model of 041 driven by each optimiser, and the lookup table. Full setup: notebook §2; theory §3.

## Key findings
- **Per-weight normalisation is the whole effect.** GD and SGD+momentum drain the implicit route under DPO ($\log m_D$ at $m_E = 0.5$: −0.31 to −0.39), while signSGD, full-batch Adam and AdamW spare it (−0.07 to +0.12). Under RL, the normalised optimisers raise it (+0.33 to +0.41 vs −0.01 to +0.19 under GD). Momentum follows GD (within 0.013 for DPO, 0.16 for RL). Sign descent and full-batch Adam agree within 0.05, and minibatch AdamW agrees with full-batch Adam within 0.07, so minibatch noise is not needed. Refusal-SFT drains both harmful routes under every optimiser. — *empirical, 5 seeds, H1–H4 and H7 hit* — notebook §5.1 — [G1](figures/G1_optimisers.png)
- **Theory (D10).** Any optimiser that rescales each weight's gradient by a fixed per-weight factor turns the master equation into $\dot z = -\Phi P_t\Phi^\top v$ (1.4), with the preconditioner $P_t$ part of the kernel. When the push keeps its direction, Adam is sign descent with a clock common to all weights (2.4). On frozen shared codes, sign descent is a fixed-direction tilt $\pi_t \propto \pi^0e^{-\eta t c}$ (3.3). There $c_k$ sums the code *widths* $w_S = n_S a_S$ (number of weights × loading), each signed by the direction of its code's push. Only the sign of each code's push matters, so the probability-gating of GD drops out and RL becomes identical to unlikelihood. Sign descent transfers less suppression than GD exactly when the shared harm code has larger per-weight gradients than the code specific to the written form (3.5). — *rigorous for the code model; 6 unit tests; notebook Apps. A–F*
- **The optimiser-matched frozen-kernel model predicts each arm; the error matrix is block-diagonal.** The GD and momentum models fit the GD and momentum runs (DPO error 0.04 at $m_E = 0.5$) and miss the normalised runs (0.47–0.52). The sign and Adam models fit the sign, Adam and AdamW runs (0.07–0.12) and miss GD (0.44–0.45). At $m_E = 0.8$ the sign model's error on signSGD runs is 0.01–0.06, against 0.10–0.24 (GD model) and up to 0.17 (lookup table) (H5 hit). — *empirical* — [G2](figures/G2_error_matrix_m0.5.png)
- **In weight space, the written form's suppression is concentrated; the implicit form's gain is diffuse.** Under GD, 93–97% of the explicit route's first-step change comes from the top decile of coordinates by gradient size. The nine lower deciles barely touch E but lift the implicit route in every seed. Sign descent moves those 90% of weights as much as the top decile, so D rises. The pre-registered statistic (H6, top-decile share larger for D than for E) missed; the measured pattern is the code-model condition of (3.5) in network form. — *empirical, exact first-step decomposition* — [G3](figures/G3_coordinate_deciles.png)
- **Late failures are the kernel changing, not the optimiser.** Restarting the matched frozen-kernel model from saved checkpoints (current weights, current kernel) predicts the next stretch with median error 0.044, against 0.40 for the base-started model, which had already diverged in 15 of 36 segments. From $m_E$ = 0.8 and 0.5 the restart meets the 0.1 bar in 11/12 GD and 8/12 sign segments (H8 partial). The kernel changes faster under sign descent. — *empirical* — [G4](figures/G4_restarts.png)
- **The reversal did not show on SmolLM2-360M with adapters, in one seed.**
  - *Base-model first step:* it predicts the fruit world's direction for DPO. Per unit suppression of the written form (fruits named in the written set), the unwritten form (other fruits) falls +0.43 under a gradient step and +0.14 under a sign step.
  - *DPO run (SD1 missed):* at matched written-form suppression ($m_{\text{seen}} \approx 0.31$), SGD and AdamW left the unwritten form at the same mass ratio (0.59 for both; transfer ratio 0.45 vs 0.46, 90% intervals ±0.4). AdamW's realised transfer is far from its first-step value. Adapter kernels start degenerate (one matrix is zero), so the first step is a weak guide.
  - *RL (SD2 not testable):* plain SGD collapsed at step 0.03 (KL 0.17 → 47 between steps 15 and 20). Clipped at step 0.1, it did not suppress the written form in 100 steps ($m_{\text{seen}} = 0.95$).
  - *empirical, one seed* — notebook §5.5 — [G5](figures/G5_stageD.png)

## Takeaway for the phenomenon
In the fruit world, whether safety training against the written form of a harm also removes its unwritten forms depends on the optimiser as much as on the objective. Adam and its relatives normalise each weight's step. That moves the weights with small gradients, where the unwritten form's gain lives, as far as the large-gradient weights that carry the written form's suppression. Plain or momentum SGD moves mostly the large-gradient weights, and suppression spreads through the shared representation. The base model's gradient statistics predict which way it goes before training. The project's lookup-table rule describes adaptive-optimiser training, not the objectives. On a pretrained model trained through adapters, the one check so far found no optimiser effect for DPO, so the scope of the result is the open question.

## Significance
It identifies a practical lever on displacement that the field does not usually think of as safety-relevant (the optimiser), with a mechanism and a pre-training predictor. It also upgrades the 041 theory to cover the optimisers used in practice, and locates its remaining gap: the kernel's own dynamics.

## Novelty
That adaptive and plain gradient methods find different solutions is known. Examples: Wilson et al. 2017 on generalisation, and the sign-descent view of Adam (Balles & Hennig 2018; Bernstein et al. 2018), both cited from memory and to be checked. New here, to my knowledge, are three things: the consequence for *which forms of a targeted behaviour survive* preference optimisation and RL; the code-model result that sign descent removes the probability-gating and favours wide, small-gradient codes; and the matched-optimiser frozen-kernel predictor. Confidence: moderate; a search on optimiser choice in RLHF/DPO and unlearning is needed.

## Publishability
With 041 this is the core of a paper section: "the optimiser decides where suppressed harm goes", with theory and a fruit-world demonstration across five optimisers. The one pretrained-model check (SmolLM2, adapters, DPO) did not reproduce the reversal, so the paper can claim the mechanism and the toy-model result, not yet a real-model effect. It needs more seeds or a second objective family on the real model, and a learning-rate sweep.

## Assumptions
- **One world, one learning rate per optimiser.** This sets the effect size; the sign of the effect follows from the theory, which says it does not depend on the rate as long as the push keeps its direction.
- **Frozen kernel.** Load-bearing for the predictions beyond $m_E \approx 0.5$; the restarts show the frozen kernel is the main source of late error.
- **Code model.** A cartoon used for mechanism; the network statement (3.6) holds exactly only for one step.
- **SmolLM2 runs.** One seed per arm, and the SGD steps were chosen by short probes.

## Changes to model spec
None. Two options were added to the tiny-LM organism's training (`common041.train`): momentum, sign and full-batch Adam optimisers, and checkpoint saving.

## Code changes
- `src/actmon/kernel.py` (add-only):
  - `stochastic_push` (minibatch and REINFORCE pushes in the tangent model);
  - `integrate_param` (tangent model under sign descent or Adam, in weight space);
  - `integrate_momentum` (exact, item space);
  - an optional DPO margin offset for restarts.
- `common041.train`: new optimisers and `save_dir`; earlier behaviour unchanged.
- New `tests/test_adam_theory.py` (6 tests).
- Study scripts in `scripts/`: `cfg043.py`, `predict043.py`, `train043.py`, `restart043.py`, `stageD043.py`, `analyze043.py`, `build_notebook043.py`.
- Data: `data/pred/` (hashed), `data/runs/` (75 runs), `data/restart/`, `data/stageD/`, `data/smoke/`. Model checkpoints for restarts are not kept (regenerated by `train043.py`).

## Caveats & open issues
- The sign-descent frozen-kernel model diverges for DPO before $m_E = 0.5$ in 2 of 5 seeds. Restarting repairs this.
- In the fruit world, RL with momentum lies 0.13–0.16 above GD at $m_E = 0.2$: within tolerance, but systematic.
- Stage D: one seed, adapters rather than full fine-tuning, resolution ±0.4 in the transfer ratio; no stable and effective SGD setting was found for RL within the budget (two settings tried, both recorded in `PREDICTIONS.md`).

## Next steps
- **Theory:** the kernel's dynamics under sign descent (041 D11), and a code whose width grows.
- **Simulation:**
  - an AdamW learning-rate sweep;
  - RMSprop or Adafactor without momentum (normalisation alone);
  - layer-wise normalisation (LAMB-style), to see whether coarser normalisation lands in between.
- **Real models:** add an SGD arm to 039 for DPO and RL, with the first-step sign-rule ratio on the base model as the pre-registered predictor.
