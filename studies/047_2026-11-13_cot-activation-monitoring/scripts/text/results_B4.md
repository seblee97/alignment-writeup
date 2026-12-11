## 15. Stage B4 — sign descent (P12, amendment A1)

Sign descent replaces each gradient component by its sign; Adam on a steady push behaves like it (043/046). With learning rate $\eta$, time is measured as $\eta \times$ steps.

**The pre-registered measure did not work.** It defined the re-encoding time through the spare-routed part of $p$. Under sign descent it never reached half its final value in 45% (level 0.5) and 80% (level 0.2) of seed × ε cells, even though harm returned to its base level in every cell.

The reason is that sign descent acts coordinate by coordinate, in a basis unrelated to the code, so it breaks the rotation symmetry that gradient descent respects. Content $p$ moved partly into spare directions (0.04–0.46 of $p$'s output) and partly into CoT directions shared with other contents (0.08–0.49).

**Amendment A1** (post hoc, after seeing these runs) replaces the measure with the time at which the $p_z$-routed part of $p$ falls below half its base value. That counts the content leaving the monitored direction, whatever its destination. The runs were repeated at fine time resolution, at $\eta = 10^{-3}$ and $10^{-4}$.

**Results under A1.**

- Content $p$ leaves $p_z$ at $t$ = 0.18–0.22 for every $\varepsilon$ from $10^{-2}$ to $10^{-6}$, at both levels and both $\eta$. The variation across ε is ×1.01–1.03, against ×3.2–3.3 under gradient descent. The spare channel grows linearly in time from any starting size, so it does not inherit the $\ln(1/\varepsilon)$ of exponential growth.
- A short phase 1 survives: $H/H_0$ dips to 0.47–0.60, then recovers to 0.96–0.99.

Absolute times are not comparable across optimisers, since their time units differ. The finding is the absence of an $\varepsilon$-dependent plateau. Under an Adam-like optimiser, a near-unused alternative code offers no protection.
