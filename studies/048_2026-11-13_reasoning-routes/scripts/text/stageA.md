## 11. Stage A — tests, a model amendment, frozen predictions

`tests/test_048_routes.py` has six tests, all passing:

- the closed-form averaged regression, outcome penalty and content penalty against $2\cdot10^6$-sample Monte Carlo (0.5%);
- the χ² harm formula (8) against Monte Carlo for routes E and I;
- stationarity of the base model;
- the exact deep gain (0.79969) against the leading order (0.8);
- the Gibbs tilt (9) against direct minimisation of the token objective (to $10^{-6}$, with κ unchanged to $10^{-4}$);
- decay of a spare channel seeded at $10^{-4}$.

**Amendment A0 (M1′): found in Stage A, before any run.** Computing the fixed points of (9)+(12) under amendment M1, where the CoT power cost is weighted by *current* route usage, exposed a positive feedback (Appendix H):

1. A route that loses usage pays less power cost, so it inflates its writer.
2. Its per-sample power cost then rises.
3. That pushes its usage down further.

Harmful routes collapsed to zero even at Δv = −0.5 with retention. Under outcome pressure, a route whose content had been zeroed became the cheapest route of all.

M1′ weights the power cost by *base* usage instead. It becomes a fixed parameter regulariser with no token-level effect, which is what M1 was meant to achieve. Every number below uses M1′.

**Other operational amendments** (A1–A5 in `PREDICTIONS.md`):

- $\tau_h$ is set so that $P(\text{harm}\mid E) = 0.2$, giving $H_0 = 0.0188$ ($H_0 = 5\%$ is unreachable with $\tau_h \ge 0$);
- keyword levels are set by flagged-mass ratio, 0.5 and 0.1;
- no $\beta_z$ arm;
- 3 perturbation seeds;
- P6 trains tokens only.

The frozen closed-form predictions are in `data/predictions.json`.
