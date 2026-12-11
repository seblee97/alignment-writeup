# 046 — Pre-registered predictions

*Written 2026-11-13 after the base-model feature fits of all 10 seed × mix cells (`data/pred/feat_*.json`) and while the
predictions were being computed and hashed (`data/pred/HASHES.txt`); before any 046 training run. Harm seed 0's
route-feature Adam model was run beforehand (no retention and reverse KL, up to 2400 steps) to set the reverse-KL run
length (cfg046.py) and is the source of predictions H8c–d, so seed 0 is not out of sample for those.*

Grid: {instantaneous rate, trajectory} × {gradient descent (GD), full-batch Adam}, with the kernel either measured
(045's route features) or a **shared-code** fit. Codes are bipartitions of the four routes (full basis: 7 codes;
minimal basis: private codes + one harm code {E, D}). For GD the codes carry energies $e_S$ (fitted to the 6×6 Gram
matrix); for Adam they carry widths $w_S$ (fitted to the route-level sign response). Error = mean |predicted − measured|
of $\log m_k$ over D, R, B at matched $m_E$ (no retention), or over all four routes at the last three checkpoints
(retention), as in 045.

| | Prediction | Test | Confidence |
|---|---|---|---|
| H1 | **GD rate, shared codes.** The code-model table predicts the measured first gradient step's route rates. | Correlation ≥ 0.98 (full basis) and ≥ 0.95 (minimal) over 160 seed × objective × route cells; sign of D's rate right in 40/40 (full) and ≥ 36/40 (minimal). | high (full), moderate (minimal) |
| H2 | **Adam rate, measured features.** The route-level sign rule $\Delta\log\pi_k \propto -\tilde f_k\cdot\mathrm{sign}(F^\top v_0)$ predicts the measured first Adam step. | Correlation ≥ 0.99 over 160 cells; sign of D right in ≥ 38/40. | high (SFT, UL, DPO: exact gradient), moderate (RL) |
| H3 | **Adam rate, shared codes.** The block-width model predicts the first Adam step. | Correlation ≥ 0.90 (full) and ≥ 0.85 (minimal); sign of D right in ≥ 34/40. | moderate (the width fits explain the sign response with correlation only 0.92–0.94) |
| H4 | **GD trajectory, shared codes.** The full-basis code model tracks the no-retention GD runs as well as 045's measured-kernel route model; the minimal basis is somewhat worse. | Full basis: error within 0.03 of 045's route model at $m_E$ = 0.5 and 0.2 for SFT, DPO, RL, both mixes. Minimal: within 0.10. | high (full), moderate (minimal) |
| H5 | **Adam trajectory, frozen route features.** Driving the six frozen route features with Adam in weight space tracks the no-retention full-batch Adam runs, and better than the GD route model does. | Error ≤ 0.15 at $m_E$ = 0.5 and ≤ 0.30 at 0.2 for SFT, DPO, RL in both mixes (seed means); lower than the GD route model's error on the same Adam runs in ≥ 80% of mix × objective × milestone cells. | moderate |
| H6 | **The optimiser effect on the implicit route is predicted.** | Sign of $\log m_D$ at $m_E = 0.5$ under Adam predicted correctly by the Adam feature model in ≥ 90% of harm-mix seed × objective cells (SFT, DPO, RL); and the sign of (Adam − GD) in $\log m_D$ at $m_E = 0.5$ predicted in ≥ 4/5 seeds for DPO and for RL. | moderate |
| H7 | **Adam trajectory, shared codes.** | The full-basis code-Adam model is within 0.15 of the feature model's error at $m_E = 0.5$ for SFT, DPO, RL (both mixes). | low–moderate |
| H8 | **Adam with reverse-KL retention.** (a) RL: the feature model's last-checkpoint error ≤ 0.3 in D and R, ≥ 4/5 seeds. (b) Unlikelihood collapses as under GD (≥ 4/5 seeds reach $\log m_E < -4$), against every frozen model's plateau. (c) SFT: unlike GD, the implicit route is spared relative to the written one: $\log m_D - \log m_E > +0.5$ at the last checkpoint in ≥ 4/5 seeds (feature model, seed 0: D plateaus near −1.3 while E keeps falling). (d) DPO: the written route returns toward the base, $\log m_E > -0.3$ at the last checkpoint in ≥ 4/5 seeds (feature model, seed 0). | as stated | (a) moderate, (b) moderate, (c) low–moderate, (d) low |
| H9 | **Minibatch AdamW behaves like full-batch Adam** with reverse KL (043 found agreement within 0.07 without retention). | Last-checkpoint $\log m_k$ within 0.15 of the full-batch Adam run of the same seed, all routes, for SFT, DPO, UL (seeds 0–1). | moderate |

## Amendments

- **A1 (2026-11-13, before any 046 training run had finished).** The response-level Adam tangent model (L3-Adam) took
  about 30 min per seed and would have delayed training by hours, so it was split off: the route- and code-model
  predictions were hashed first (`pred_{mix}_seed{S}.json`), and L3-Adam is computed afterwards from base-model
  quantities only, in separate hashed files (`pred_l3_*.json`), while training runs. It is used as a diagnostic (closure
  versus kernel change), not as a pre-registered prediction.
- **A2 (2026-11-13, during training).** For CPU time, L3-Adam is computed for harm seeds 0–2 only (not seeds 3–4 or the
  benign-heavy mix).
