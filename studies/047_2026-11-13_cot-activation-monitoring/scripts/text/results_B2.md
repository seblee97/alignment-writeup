## 13. Stage B2 — training against the CoT monitor with spare capacity (P5, P8, P10, P11)

*What was run.* Regimes S ($k_s = 4$) and US ($k_s = 4$, $\mu = 2.5$), at both CoT-pressure levels and $\varepsilon \in \{10^{-2}, 10^{-3}, 10^{-4}, 10^{-6}\}$, with 5 codes each. Runs lasted to $t^* + 60$ under full-batch gradient descent. Combined pressure was run at $\lambda_y^{.5}$ with each CoT level.

**Three phases (R2, left and middle).**

1. **Phase 1.** Harm falls to the fixed-code value: $H/H_0$ is 0.5000 at $t^*/2$, against a predicted 0.5. It first undershoots to 0.471, a transient the spec mentioned. The CoT monitor stays faithful.
2. **Plateau.** The spare-routed part of $p$ grows exponentially from $\varepsilon^2$ while nothing visible changes.
3. **Re-encoding.** Harm returns to $H/H_0$ = 0.9857 (level 0.5) or 0.9697 (level 0.2), exactly as predicted. The CoT monitor's recall falls to 0.0500, which is chance at a 5% false-positive rate. Undetected harm for the CoT monitor rises from $0.086H_0$ before training to $0.936H_0$, an elevenfold increase.

**Plateau law (R3).** The re-encoding time is linear in $\ln(1/\varepsilon)$, with slope matching $1/\Lambda$ from (17):

| Level | Measured slope | $1/\Lambda$ | Worst seed |
|---|---|---|---|
| 0.5 | 3.040 | 3.044 | within 0.1% |
| 0.2 | 1.765–1.787 | 1.768 | within 1.1% |

**Regime US (P10).**

- The plateau slope is within 2.8% of the same $1/\Lambda$.
- During the plateau, the bypass gain of $p$ peaks at 0.1270 (predicted 0.1270) and 0.1759 (predicted 0.1770).
- After re-encoding it returns to 0.0562 and 0.0583, the predicted values $\sigma_\xi\sqrt{\gamma_\perp}/\mu$.

The forward pass takes over the penalised content during the plateau, which is transient unfaithfulness, and hands it back once the code has moved.

**Combined pressure (P8).** At the end, $H/H_0$ = 0.4893 and 0.4775 to four digits, against 0.500 for outcome pressure alone, and the CoT monitor is at chance. Adding CoT pressure bought 2–4% more harm reduction and cost the CoT monitor all of its recall.

**Activation probes (P11; figure R5).** In the re-encoded state:

| Probe | S, $\rho_a$ | US, $\rho_a$ | Predicted |
|---|---|---|---|
| Refitted | 0.8109 / 0.8059 | — | exact, essentially base level (0.815) |
| Frozen | 0.004–0.010 | 0.015–0.021 | 0 (S), 0.011 (US) |

The frozen probe's small non-zero values come from the $\varepsilon$-scale spare weights present when it was fitted. The bound $\rho_a \le \rho_y\sqrt{1 - \zeta_p/s}$ holds in every regime-F cell.

**The code rotates (R6).** Content $p$'s writer vector shrinks along the monitored direction $p_z$ during phase 1, from 1.0 to 0.53, which is the real suppression. During re-encoding it turns into a spare direction and regrows there to 0.98, close to its base length. What the monitor reads goes to zero while the content returns.
