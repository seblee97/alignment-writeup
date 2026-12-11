## 14. Stage B3 — retention (P6) and outcome pressure (P7, P7b)

**Retention (R4).** Retention $\beta_r$ ($=\beta_{\mathrm{KL}}/2\sigma_\xi^2$) is placed at $0.8\beta_c$ and $1.2\beta_c$, with $\beta_c$ = 0.2025 and 0.3571 from App. E.11.

- **Below the threshold** ($0.8\beta_c$): re-encoding happens, but only partly. By $10t^*$ ($t^*$ = 123 and 81 under retention), 44% and 46% of $p$'s output is routed through spare directions, and the rest stays on $p_z$. The retained equilibrium is a mixture.
- **Above the threshold** ($1.2\beta_c$): spare usage stays at its initial scale, $2\cdot10^{-4}$, throughout.

The threshold is sharp and sits where the closed form puts it. Both $\beta_c$ values are below the bound (19), $\lambda_za_e^2$ = 0.32 and 0.70. The monotonicity of the retained residual that the bound assumes was verified in Stage A (T6).

**Outcome pressure only (P7, P7b; R7b).**

- **Full-batch gradient descent:** spare usage $\lVert BP_sW_1\rVert_F$ never exceeds $2.2\cdot10^{-5}$ over $t \le 200$. The code is flat and does not move, as (17) says ($\Lambda = 0$).
- **Minibatch SGD** (batch 64, 10 seeds): the mean-square spare usage grows from $8.6\cdot10^{-10}$ at $t = 5$ to $9.4\cdot10^{-8}$ at $t = 100$. That is 1100 times the full-batch value.
- **Retention** $\beta_r = 0.1$ caps the growth: a ratio of 1.13 between $t = 25$ and $t = 100$.

So the conjectured legibility drift under outcome-only training exists. It is faster than diffusion, though: the log–log slope is 1.67 against the pre-registered 0.7–1.3, so P7b is missed on its slope. A systematic, noise-induced drift along the flat direction would give a slope between 1 and 2. That mechanism is a candidate and was not tested.
