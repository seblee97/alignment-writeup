## 13. The token level with retention (P2, P3): the Gibbs fixed point is the attractor, but rare tokens are slow

*What was run.* With token retention ($\beta_\pi = 0.25$): references (no pressure) at Δv ∈ {−0.5, 0, +0.5}, and each pressure at two levels × three Δv. 3 seeds, $t = 400$, learning rate 0.1. Outcome pressure at the strong level used learning rate 0.01, after a divergence at 0.1.

**Route masses (Q1).**

- They match the fixed point of (9)+(12) where the routes carry appreciable mass: within 0.0045 for every Δv = 0 and Δv = +0.5 cell.
- **P3 misses on Δv = −0.5 cells** (deviations up to 0.013): harmful routes there hold 1–2% of the mass, and their logits relax at a rate proportional to $\beta_\pi\pi_\tau$.
- A post-hoc diagnostic to $t = 4000$ (`data/long.json.gz`) brings route masses to within 0.0011 of the fixed point.

**P2 misses outright.** The pass-1 slopes κ move by up to 0.47 at $t = 400$ and are still moving at $t = 4000$ (up to 0.2). The equilibrium has κ unchanged (Stage A test V4), but gradient descent reaches it only on the slow timescale $1/(\beta_\pi\pi_\tau)$, and synonyms with mass of order $10^{-4}$ are the slowest.

Without retention there is no equilibrium, and κ moves by up to 1.07 (§14). In neither regime do the κ changes target deep features: pass 1 has no access to them. That part of §4.1's claim holds by construction.
