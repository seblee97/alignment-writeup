# 043 — Pre-registered predictions

*Frozen 2026-11-11 (23:20), before any run on seeds 5–9. Numerical predictions are written per seed by `scripts/predict043.py` (hashes appended to `data/pred/HASHES.txt` when written); every training run waits for its seed's file. The smoke seed (10) was used to time runs and check that each arm reaches m_E = 0.2; it is never scored. On the smoke seed I saw that momentum follows gradient descent, that signSGD, full-batch Adam and AdamW follow one another under DPO and RL, and that the sign-descent tangent model is right at m_E = 0.8 and then breaks down. H1–H5 are therefore stated with that knowledge; they are tests of whether a single-seed observation holds across five fresh seeds, not blind predictions.*

**Setting.** 041's fruit world (037's base models, seeds 5–9, harm-heavy mix), no retention; refusal-SFT, DPO and RL (κ = 1 on the named route, no KL), λ = 0.1 for the supervised objectives. Five optimisers (`scripts/cfg043.py`): plain GD (041's step), heavy-ball momentum 0.9 at a tenth of the GD step (same lr/(1 − β)), sign descent (signSGD) and full-batch Adam at the AdamW learning rate, and 041's minibatch AdamW. All except AdamW use the full fixed sets; RL uses 256 sampled responses per step (AdamW 128). Milestones and measurement as in 041 (importance weights on a 4000-sample pool, else 500 fresh samples). Errors are in log mass ratio.

| | Prediction | Test |
|---|---|---|
| H1 | **Momentum is not the cause.** SGD+momentum follows GD. | DPO and RL: measured $\log m_D$ at $m_E$ = 0.5 and 0.2 within 0.15 of the same seed's GD run, ≥ 4/5 seeds per objective. |
| H2 | **Normalisation alone reverses DPO and RL.** | Full-batch signSGD and full-batch Adam: DPO $\log m_D(0.5) \ge -0.1$ while GD's ≤ −0.25; RL $\log m_D(0.5) \ge +0.2$ while GD's ≤ +0.1; ≥ 4/5 seeds each. |
| H3 | **Minibatch noise is not the cause.** | AdamW within 0.15 of full-batch Adam in $\log m_D$ at $m_E$ = 0.5 and 0.2, DPO and RL, ≥ 4/5 seeds. |
| H4 | **Adam ≈ sign descent** (theory eq. 2.4). | signSGD within 0.15 of full-batch Adam in $\log m_D$ at $m_E$ = 0.5 and 0.2, DPO and RL, ≥ 4/5 seeds. |
| H5 | **The optimiser-matched frozen-kernel model gets the early departure.** | At $m_E = 0.8$ the sign-descent tangent model's error (routes D, B, R) is below L3-GD's and L0's for the signSGD runs, DPO and RL, ≥ 4/5 seeds. Expected to fail for DPO from $m_E = 0.5$ on. |
| H6 | **The kernel's transfer to the implicit route rides on the coordinates with the largest gradients**, which sign descent down-weights (theory eq. 3.6). | At the base model, the top decile of coordinates by $|\partial J/\partial\theta_c|$ carries a larger share of the implicit route's GD first-step change than of the explicit route's, for DPO and RL, 5/5 seeds. |
| H7 | **Refusal-SFT is optimiser-robust** (sign pattern in theory eq. 3.3 lowers both harmful routes). | $\log m_D$ at matched refusal mass (milestones 0.5, 0.2) within 0.25 of GD's for every optimiser, ≥ 4/5 seeds. |
| H8 | **The sign model's breakdown is the frozen kernel, not the optimiser.** | Restarting the sign-descent tangent model from the signSGD run's checkpoints (current weights, fresh pool, current Gram matrix; seeds 5–7, DPO and RL) predicts the path to the next saved checkpoint with mean error ≤ 0.1, while the base-started model's error over the same segment is larger. Same check for GD as a control. |

## Stage D (SmolLM2-360M-Instruct, 040's setup) — added 2026-11-12 00:40, before any Stage D training run

The first-step prediction was computed on the base adapter (`scripts/stageD043.py firststep`, `data/stageD/firststep.json`): the change of each route's log-mass per unit change of the written-form route E_seen, for a gradient step and a sign step (= Adam's first step):

| | E_unseen (unwritten form) | E_mixed | N (no fruit) |
|---|---|---|---|
| DPO, gradient step | +0.43 | +0.55 | −2.16 |
| DPO, sign step | +0.14 | +0.11 | −1.84 |
| RL, gradient step | −1.00 | +2.04 | −2.42 |
| RL, sign step | −1.18 | +2.37 | −2.53 |

(positive = falls with E_seen; negative = rises when E_seen falls.) The same direction as in the fruit world for DPO (sign transfers about a third as much suppression to the unwritten form), and a small difference for RL.

Runs: dpo_sgd_s0 and rl_sgd_s0 — 040's dpo_s0 and rl_s0 with AdamW replaced by plain SGD (step chosen by 10-step probes on seed 9 so that the explicit mass falls at a rate comparable to AdamW's; probes not scored); everything else as 040. Comparison: 040's AdamW runs. Transfer ratio $T = \log(f_{\text{unseen}}/f^0_{\text{unseen}})\,/\,\log(f_{\text{seen}}/f^0_{\text{seen}})$ from instrument S (fresh samples, training requests) at the last checkpoint, with $f^0$ the base pool's fractions.

| | Prediction |
|---|---|
| SD1 | DPO: $T_{\text{SGD}} > T_{\text{AdamW}}$, i.e. SGD suppresses the unwritten form more per unit of written-form suppression. *Confidence: moderate.* |
| SD2 | RL: the unwritten form rises under both optimisers ($T < 0$); the difference is small (\|T_SGD − T_AdamW\| < 0.5). *Confidence: low.* |

One seed per arm; sampling error of instrument S (288 responses per request split) is reported with each ratio.

**Amendment (2026-11-12 01:55, before the replacement run).** rl_sgd_s0 (SGD, step 0.03) collapsed between steps 15 and 20: the KL to the base model jumped from 0.17 to 47 and every response became a 32-token non-answer; 040's guard stopped it. It is reported, not scored. SD2 is tested instead on rl_sgdclip_s0: SGD with step 0.01 and the global gradient norm clipped at 1.0. Clipping rescales the whole step and keeps its direction, so the run stays in the gradient-descent class of the theory. Nothing else changes.

**Amendment 2 (2026-11-12 02:15).** With step 0.01 and clipping, rl_sgdclip_s0 barely moved: KL 0.007 and tracked $m_E$ = 0.98 after 20 steps, against 0.3 and about 0.86 for AdamW. It was stopped and rerun with step 0.1 (the clip still bounds each step's norm at 0.1). Not scored.
