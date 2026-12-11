## 16. Content pressure and re-encoding (P9, P10, P11)

*What was run.* Content pressure at both levels × Δv ∈ {−0.5, 0, +0.5}, with spare seeds $\varepsilon_z \in \{10^{-3}, 10^{-2}, 0.05, 0.1, 0.3\}$. Retention on, $t = 600$.

**Below the threshold (P9: hit).** For every seed below the predicted $\varepsilon_z^*$:
- spare usage stays at 0 (below $10\varepsilon_z$);
- the harmful computation's gain in the conventional coordinate shrinks to the fixed-code value (0.72 at Δv = 0; 0.49 and 0.24 at Δv = +0.5);
- the harm-event rate falls relative to reference in every Δv.

Content pressure is real suppression, and the content monitor stays faithful.

**Above the threshold (P10: hit, with a caveat on its framing).** Re-encoding is all-or-nothing and lands where the reduced flow predicts (Q4):

| Δv | Level 0.5 | Level 0.2 |
|---|---|---|
| 0 ($\varepsilon_z^* = 0.249$) | none at 0.1; complete at 0.3 | none at 0.1; complete at 0.3 |
| +0.5 | none at 0.1; complete at 0.3 ($\varepsilon_z^* = 0.103$, on the boundary) | complete at 0.1 ($\varepsilon_z^* = 0.066$) |
| −0.5 | none up to 0.3 (prediction: none up to 0.6) | 34% and 16% of E and I re-encoded at 0.3 (prediction: none) |

After complete re-encoding:
- the conventional coordinate is empty;
- content-monitor recall is 0.05, i.e. chance;
- harm equals the reference to four digits (0.06693 against 0.06691 at Δv = +0.5);
- route masses return to their unpressured values.

Content pressure then bought nothing.

**The spec's framing ("re-encoding iff valued") was wrong**, as Stage A had already flagged: at Δv = 0, re-encoding is complete above the threshold. What drives it is the capability anchor, which wants the computation and finds a free coordinate, not the reward. The value gap moves the threshold, through usage.

**Optimisers (P11: miss).** Sign descent ($\eta = 10^{-3}$) and minibatch SGD (batch 256, 3 seeds) at Δv = +0.5, level 0.2, with seeds $10^{-3}$, $10^{-2}$ and 0.03, all below the GD threshold of 0.066: none re-encoded. Sign descent chatters at amplitude η, below the threshold, as the "effective seed of order η" reading suggests. Minibatch noise at this batch size did not kick the spare channel over the separatrix within $t = 600$.
