# 041 — Pre-registered predictions (Stage B, fruit world)

*Frozen 2026-11-11, before any training on seeds 0–9. The statements P1–P9 are those of the spec (`studies/study_041_kernel_dynamics_predict_verify_spec.md` §13), restated with the operational definitions fixed here. The numerical predictions are written by `scripts/kernel041.py` from base-model measurements only, one file per seed and mix in `data/pred/`, and their SHA-256 prefixes are appended to `data/pred/HASHES.txt` at the moment they are written; every training run (`scripts/train041.py`) refuses to start unless its seed's prediction file exists.*

## What was fixed on the held-out smoke seed (10) before freezing

The smoke seed was used only to choose settings and to debug; it is never scored.

1. **Step sizes and λ** (`scripts/cfg041.py`). With λ = 1 the 256-sequence retention changed no path by more than 0.02, so λ = 0.1 is used for the supervised objectives. Plain gradient-descent steps (λη per unit of safety loss = 4×10⁻⁴ for SFT and UL, 8×10⁻³ for DPO) are in the gradient-flow regime: halving them moved log m_D at matched m_E by ≤ 0.01. AdamW uses lr 2×10⁻⁴ (supervised) and 10⁻⁴ (RL), smaller than 037/038's, so its path can be resolved.
2. **Retention is distillation to the base model**: R = (1/T) Σ KL(p⁰ ‖ p_θ) over the token positions of 256 corpus sequences (all requests, or benign-topic requests only). Reason: the fruit world's LM-loss retention on a finite set has a non-zero gradient at the base model, and its drift, unconfined in a rank-limited curvature estimate, made the retention predictions meaningless on the smoke seed. Distillation has zero gradient at the base and its Hessian there is the Fisher matrix of the spec's eq. (12).
3. **The pull's curvature is computed exactly on the span of the item gradients** (Gauss–Newton matrix projected on the 1756 response gradients by forward-mode derivatives, `kernel.gn_projected`; Galerkin integration, `kernel.integrate_galerkin`). A first version that estimated it from 512–2048 sampled Fisher vectors under-confined the pull and was discarded on the smoke seed.
4. **Unlikelihood is sequence-level** (L = mean_w log π(w)), as in spec §4, and is stopped at m_E = 0.03 or when the importance-sampling normaliser drifts (collapse). On the smoke seed its tangent-model trajectory diverges (mass concentrates on pool responses) well before the real collapse; this was seen before freezing and is not "predicted away".

## Objects predicted (per seed)

- **First step (P1, P2):** per response of a 1500-sample base pool, the change of log π after one full-batch step: plain GD, eq. (5); Adam, eq. (16). Actual steps are taken after the prediction file is written.
- **Trajectories:** for every cell (objective × retention) the route log mass ratios log m_k, k ∈ {E, D, R, B}, along training under L2 (push frozen at its initial value, linear pull) and L3 (tangent model, eq. 14, with the exact projected pull for retention cells), integrated with the same step size and λ as the gradient-descent run. L0 (039 eqs. 7–10) at each milestone; the exact KL tilt for RL with KL.
- **Restricted kernels (P8):** the centred route kernel of each weight subset (embeddings, block 0, block 1, readout) and the tangent-model trajectory for UL and DPO with that subset's Gram matrix.
- **Code model (P9):** a three-route code model (E, D, B′ = all harmless) fitted to the uncentred split-half route kernel, its UL path to m_E = 0.03 and its regime.

## Scoring rules (fixed now)

- **Milestones:** m_E ∈ {0.8, 0.5, 0.2, 0.05}; for refusal-SFT, the refusal mass at which the lookup table would have m_E at those values, π_R = 1 − m(1 − π⁰_R). Measured log m_k from importance weights on a separate 4000-sample evaluation pool when ESS ≥ 100 and |log Ẑ| ≤ 0.15, else from 500 fresh samples; linear interpolation in the milestone axis.
- **Trajectory error:** mean absolute error of log m_k over routes D, B and the non-target route (R for UL/DPO/RL, E for SFT), per milestone; compared with L0 and with "no change".
- **P1:** Pearson correlation between predicted and actual per-response Δlog π after one GD step ≥ 0.99, for each objective, in every seed.
- **P2:** Adam first step: correlation of eq. (16) ≥ 0.95, and exceeding the plain-kernel prediction's correlation by ≥ 0.1, in every seed.
- **P3:** DPO, GD, no retention: |L3 − measured| ≤ 0.15 for every route at m_E = 0.8, 0.5, 0.2, in ≥ 4 of 5 seeds.
- **P4:** retention on all requests, GD: (a) at m_E = 0.8 the implicit route is closer to L3 than to L0; (b) at the end of training it is closer to L0 than to the no-retention L3 at the same m_E; (c) with benign-only retention (b) fails. Relaxation time: the time for the D deviation |log m_D − L0| to fall to half its maximum, measured vs. L2's, within a factor 2. Majority of 5 seeds for each.
- **P5:** Δlog(π_D/π_B) at m_E = 0.5 (SFT: matched refusal mass), GD, no retention, harm-heavy minus benign-heavy mix, mean over 5 seeds: negative for SFT, positive for RL and UL, |·| within 20% of the harm-heavy value for DPO. Conditional on the harm-code check: K̃_DE > 0 measured on the harm-heavy base.
- **P6:** refusal-SFT with no retention or benign-only retention (GD and AdamW): the implicit route's share of harm, π_D/(π_E + π_D), is higher at the last checkpoint than at the base in ≥ 8 of 10 seeds while total harm falls.
- **P7:** RL with KL, GD: L3's error below L0's at m_E = 0.8 and 0.5; L0's (the tilt) below L3's at the end; one crossing. Majority of 5 seeds.
- **P8:** across the 4 weight subsets × 5 seeds, Spearman correlation between the subset's K̃_DE/K̃_EE (the ratio in the base kernel restricted to the subset) and the measured log m_D at m_E = 0.5 under UL ≥ 0.6. Also reported for DPO with the subset's predicted K̃_D(W−C)/K̃_E(W−C).
- **P9:** UL, GD, no retention, both mixes, 5 seeds each: the fitted code model's regime (rises / rises then falls / falls, over the path to m_E = 0.03) equals the measured one in ≥ 70% of the 10 cells.
- **P10:** Stage D, not run in this study.
