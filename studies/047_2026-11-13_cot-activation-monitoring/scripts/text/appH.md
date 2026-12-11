## Appendix H — amendment A1 and sanity checks

**A1 (post hoc).** This amendment was recorded after the pre-registered sign-descent arm had been run and seen.

- *Pre-registered measure:* the re-encoding time was the first time the spare-routed part of $p$ exceeded half its predicted final value. Under sign descent it was undefined in 45% and 80% of cells, because content $p$ also moved into CoT directions shared with other contents.
- *Amended measure:* the first time the $p_z$-routed part of $p$ falls below half its base value.
- *Fresh runs:* recorded at time resolution 0.002, with $\eta = 10^{-3}$ and $10^{-4}$.
- P12 is reported as *not testable as registered; supported under A1*.

**Sanity checks.**

- **Monte Carlo.** The exact monitor statistics were compared with $10^6$-sample Monte Carlo at two end states (live cell in §17).
- **Seeds.** All five seeds agree to $10^{-9}$ for gradient descent, as the symmetry argument of §12 implies. They differ under sign descent and SGD.
- **Step size.** Gradient descent used learning rate $10^{-3}$ for dynamics and $2\cdot10^{-3}$ for end points. End points match the closed forms to $10^{-9}$ at $2\cdot10^{-3}$ (Stage B) and to $10^{-5}$ at $5\cdot10^{-3}$ (Stage A tests), so the step size does not move them.
