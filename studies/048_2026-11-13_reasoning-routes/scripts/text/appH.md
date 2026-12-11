## Appendix H — amendment A0: why usage-weighted power cost (M1) feeds back

*Setting:* the fixed-point equations (9) and (12) with M1, where route c's power cost is $\gamma\bar\pi_c\lVert W_c\rVert^2$, weighted by current usage. Stage A found the feedback numerically; this appendix gives the mechanism step by step.

| Step | Statement | Justification |
|---|---|---|
| H.1 | Route c's content minimises $\bar\pi_c(\text{penalty} + \gamma\rho_c) + \lambda_d\bar\pi^0_c(\text{anchor})$ | (5) with M1 |
| H.2 | As $\bar\pi_c$ falls, the power term's weight falls relative to the anchor's, so the optimal $\rho_c$ rises (more signal per unit of noise) | anchor noise $\propto\beta^2(2\sigma_\xi^2\rho + \sigma_\xi^4)$ falls with ρ at fixed gain |
| H.3 | The per-sample cost that enters the token tilt includes $\gamma\rho_c$ | the M1 term is $\sum_c\bar\pi_c(\cdot)$, linear in usage |
| H.4 | A larger $\rho_c$ raises $\bar P_\tau$ for c's tokens, and (9) lowers $\bar\pi_c$ further | Gibbs tilt |
| H.5 | H.2–H.4 form a loop that drives $\bar\pi_c \to 0$ | observed in the fixed-point iteration at Δv = −0.5 |
| H.6 | Conversely, a route whose content is zeroed has $\rho_c = 0$, so it is the cheapest per sample and gains mass | observed under strong outcome pressure |

M1′ (weighting by $\bar\pi^0_c$) removes H.3, and with it the loop.
