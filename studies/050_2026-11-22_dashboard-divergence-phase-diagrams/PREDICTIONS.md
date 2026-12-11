# 050 — Expectations

## Status of this file
Study 050 was first run on 2026-11-22. Its working files (this file with the original expectations D1–D5, the notebook, figures, data and code) never reached the project folder and are lost. Only the summary survived, in the claude.ai project (`claude/study_050_dashboard_divergence_phase_diagrams.md`).

The study was **re-run from scratch on 2026-11-25** from that summary. The original D1–D5 cannot be recovered, so the re-run has no pre-registered scientific predictions of its own. Instead, the expectations below are **reproduction targets**: the numbers the original run reported. They were written after five spot-check curves at the defaults (used to debug the code) and before any grid was run. A re-run that misses a target by more than its stated tolerance is reported as a discrepancy, not silently adjusted.

Grids differ from the original in detail: the original grid values were not recorded in the summary, so the re-run chooses its own (56 base rates, 38 angles, 30 sharpness values, 30 flag budgets). Counts of curves in each class are therefore not expected to match; fractions and thresholds are.

## Reproduction targets (from the original summary)

| | Target | Tolerance |
|---|---|---|
| R1 | $dH/d\lambda < 0$ everywhere | exact |
| R2 | $U$ is either monotone falling or a single hump; no other shape; the sign of the initial slope of $\ln U$ decides which, in every curve | exact (no exceptions) |
| R3 | Threshold $H_0^* = 16.70\%$ at the defaults ($\theta = 15^\circ$, $a/\sigma = 8$, $\alpha = 5\%$, both graded) | ±0.02 pt |
| R4 | Onset: $\max_\lambda U/U_0 - 1 \propto (H_0 - H_0^*)^2$, fitted exponent ≈ 2; sizes $2.9\times10^{-5}$, 0.28%, 2.4%, 25% at 0.1, 1, 3, 10 points above | exponent ±0.05; sizes ±20% |
| R5 | Audit sizes ≈ $1.3\times10^8$, $1.5\times10^6$, $10^4$ outputs per model at 1, 3, 10 points above | within a factor 1.5 (the original's test convention is not recorded) |
| R6 | Threshold ranges: 16.7% (near $\theta = 13^\circ$) to 21.5% ($60^\circ$); 21.6% ($a/\sigma = 1.5$) to 16.5% ($a/\sigma = 16$); 20.3% ($\alpha = 0.5\%$) to 7.2% ($\alpha = 30\%$); regimes agree within 0.3 pt | ±0.3 pt |
| R7 | At the peak of $U$ ($H_0 = 30\%$, $\theta = 15^\circ$): $U/U_0 = 1.46$, flagged harm 0.50, flag rate 0.57, $H/H_0$ 0.59, precision 0.77 (from 0.89); $U$ back to $U_0$ after 77% of harm is removed; flagged harm at the peak 0.33–0.81 (10th–90th percentile) across the hump region | ±0.02 on ratios; percentiles ±0.05 |
| R8 | Flag rebound under the default (both-graded) monitor in about 40% of $(H_0, \theta)$ cells (895/2240), above the untrained value in about 14% (307/2240), up to ×3.6 from the minimum and ×2.9 above untrained; example $H_0 = 30\%$, $\theta = 60^\circ$: flags ×1.55 while $H/H_0 = 0.65$; reaches $H_0 = 4\%$ at $\theta \ge 39^\circ$; never in the mixed regime | fractions ±10 pt (grid-dependent); example ±0.02; "never in mixed" exact |
