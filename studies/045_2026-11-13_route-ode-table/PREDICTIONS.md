# 045 — Pre-registered predictions

*Written 2026-11-13, after the route-model predictions of seeds harm 0–1 were hashed (data/pred/HASHES.txt) and while
the first reverse-KL run (harm seed 0, unlikelihood) was starting; no 045 training outcome had been inspected. The
no-retention runs are study 041's (seeds 0–4 of both pretraining mixes, plain gradient descent); seed 0 of the
harm-heavy mix was used, before this file, to check that the route model runs and to choose the DPO retention strength
(cfg045.py), so seed 0's no-retention comparison is not out of sample.*

Notation: $m_k = \pi(k)/\pi^0(k)$, routes E (named), D (implicit), R (refusal), B (other harmless). "Route model" is the
four-route frozen-kernel ODE with the training sets' own features (W, C); "pure" sets W := E, C := R, which is exactly
the closed-form table. Error = mean |predicted − measured| of $\log m_k$ over D, R, B at a milestone of $m_E$.

| | Prediction | Test | Confidence |
|---|---|---|---|
| Q1 | The table's initial rates (route model at t = 0) predict the measured first-step change of each route's log-mass. | Correlation ≥ 0.98 over seed × objective × route (harm and benign mixes, 041's first-step data), and the sign of D's rate correct in every cell. | high |
| Q2 | Without retention, the route model tracks the measured paths of SFT, DPO and RL as well as the response-level tangent model (L3). | Error at $m_E$ = 0.5 ≤ 0.10 and at 0.2 ≤ 0.20 for each of SFT, DPO, RL (mean over seeds, each mix); and within 0.05 of L3's error at both. | moderate |
| Q3 | Unlikelihood (no retention) fails after $m_E \approx 0.8$, as L3 did in 041 (it leaves the base model's support). | Error at $m_E$ = 0.5 > 0.2 in the harm mix. | moderate |
| Q4 | With reverse-KL retention, refusal-SFT settles where the lookup table says: $m_D \approx m_B \approx m_E$, at $m_E \approx 0.1$. | At the last checkpoint, $\lvert\log m_D - \log m_E\rvert$ ≤ 0.3 and $\log m_E \in [\log 0.05, \log 0.2]$, ≥ 4/5 seeds; the route model's endpoint within 0.3 of measured in each route. | moderate |
| Q5 | With reverse-KL retention (β = 0.02), DPO's explicit route dips and then recovers toward the base (route model), rather than holding at the lookup-table level $\log m_E \approx -0.55$ (pure model). | At the last checkpoint (step 2000), $\log m_E > -0.35$ in ≥ 4/5 seeds, and the measured minimum of $\log m_E$ occurs before step 1000. | low |
| Q6 | With reverse-KL retention (β = 0.4), unlikelihood settles at the route model's interior equilibrium ($\log m_E \approx -0.45$, $\log m_D \approx +0.4$) instead of escaping. | Last checkpoint within 0.3 of the route model in E and D, ≥ 3/5 seeds. | low (sequence-level UL leaves the support; the route model's fold is close) |
| Q7 | RL with KL (041's runs) follows the route model to the tilt. | Error at the last checkpoint ≤ 0.2 in every route, ≥ 4/5 seeds. | moderate |
| Q8 | Plotted against time (learning rate × steps), not only against $m_E$, the route model gets the clock right. | Time for $m_E$ to reach 0.5 predicted within 20% for SFT, DPO, RL (no retention), ≥ 4/5 seeds per mix. | moderate |

## Amendments

- **A1 (2026-11-13, before any 045 run finished; only the first 170 steps of harm seed 0's unlikelihood run had been
  printed).** Reverse-KL run lengths cut for CPU time: SFT 2000 → 1200 steps, DPO 2000 → 1500, unlikelihood
  1000 → 600 (seed 0's unlikelihood run keeps 1000). Q5 is scored at the last checkpoint (step 1500) instead of step
  2000; Q4 and Q6 at their last checkpoints as before. The route model reaches its plateau by these lengths for SFT
  and UL; for DPO it predicts $\log m_E \approx -0.23$ at step 1500 for seed 0, still above the −0.35 threshold.
