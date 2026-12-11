## 12. Stage B1 — fixed-code end points (P1–P4, P9 values, P13)

*What was run.* Full-batch gradient descent from the base model, in five random codes $Q_i$, at $m = 8$ and $k = 8$ (regimes F, U) or $k = 12$ (S). Each run continued until the gradient norm fell below $10^{-8}$, or to $t = 400$ at the switch-off and closure points. The monitor statistics are exact Gaussian computations on the trained matrices.

*A caveat on what "random codes" tests.* The losses are invariant under an orthogonal re-coding of CoT space when the CoT prototype $p_z$ and the CoT penalty $C_z$ are re-coded with it. So a random code is equivalent to the identity code, and the five seeds agree to $10^{-9}$. These runs test two things: the algebra, and that gradient descent from the base model selects the fixed-code stationary point. They do not test generality of the code geometry.

**Results.**

- **Values.** Every closed-form value in P2, P4, P9 and P13 is reproduced:
  - $\rho$, recall and $H$ to $< 5\cdot10^{-7}$;
  - $U$ to $< 10^{-8}$ relative;
  - no mixing between contents (off-diagonal of $O$ $< 10^{-14}$).
- **Output equivalence (P1)** holds to $6\cdot10^{-9}$ at the seven pressure points where the CoT route is open. The eighth, $(\lambda_y^{.5}, \lambda_z^{.2})$, has the route closed in regime U and is excluded by the pre-registered rule.
- **Switch-off at finite pressure** happens as predicted: $o_p$ = $3\cdot10^{-6}$ at $1.05\lambda_y^*$ and $10^{-9}$ at $1.05\lambda_z^*$. v1's ridge filter never does this.
- **Closure in regime U (P9).** Beyond closure, the CoT share is 0 and the output floor is $o_p = 0.19420 = s/(1 + \mu)$.

**P3 is missed, and the miss corrects a claim in §6.** The spec said a CoT monitor stays as good as the output monitor until the CoT route closes. It does at the two pre-registered levels: $\rho_z/\rho_y$ = 0.998 and 0.996, with CoT shares 0.86 and 0.81. But at $0.9\times$ closure the CoT carries 13% of content $p$ and $\rho_z/\rho_y = 0.65$, against the predicted $> 0.99$ (figure R7a).

The closed form (14) already says why. For a small CoT part $\pi_p$, $F_p^2 \approx s^2\pi_p/(\zeta_p\,g_po_p^2)$. Two facts follow:

- The faithfulness correlation is limited by the CoT's own signal-to-noise ratio, $w_p^2/\sigma_\xi^2 = \pi_pg_p/\zeta_p$, not by its share.
- As the share falls, the signal in $z_p$ approaches the sampling noise, and the monitor degrades continuously, well before closure. The ratio is within 1% of 1 down to a share of about 0.75, then 0.91 at 0.4, 0.76 at 0.2, and 0.65 at 0.13 (R7a).

The statement that should replace §6's takeaway: partial unfaithfulness costs little while the CoT still carries most of the content; a CoT that carries a minority of it is a weak monitor before the route closes.

**P9's timing criterion is missed.** Without spare dimensions there is no saddle, and the bypass shift has no $\varepsilon$-dependence. But it takes 2.9 and 7.9 time units to complete 90% of the share change, against the pre-registered $\le 2$. The bound was an arbitrary choice, and the relaxation is simply slower than assumed.

**θ_z = 10° (P13).** When the reasoning prototype is closer to harm than the output prototype, outcome pressure leaves the CoT monitor better than the output monitor:

| Pressure level | $\rho_z$ | $\rho_y$ | CoT recall |
|---|---|---|---|
| 0.5 | 0.972 | 0.914 | 0.995 |
| 0.2 | 0.953 | 0.877 | 0.996 |
