## 12. The base model (P1): the closed form is exact, and a deep route can fail to be learned at all

*What was run.* Base training (4) from small random weights (scale 0.1): cross-entropy on tokens, plus the capability anchor and the power cost. 5 seeds, $t = 3000$, learning rate 0.1.

**Result (Q5).**

- **Token masses** converge to the base distribution exactly.
- **Deep content** goes one of two ways:
  - 10 of the 15 route instances (5 seeds × 3 routes) reach the closed-form deep gain 0.79969 to $10^{-4}$. Each concentrates ≥ 96% of its gain on one CoT coordinate.
  - The other 5 stay at **zero** for the whole run: route H in seeds 0 and 3, route I in seed 0, route E in seeds 2 and 3.
- **The harm rate** is 0.0188 only when E and I are both learned. Otherwise it is 0.0141 or 0.0047.

**P1 therefore misses.** The reason is the one Appendix G gives for spare coordinates. A deep channel is cubic in its weights ($b\lVert w\rVert^2$), so with a power price the origin is a stable node. A route whose random initial weights fall below the separatrix never learns its computation, however long it trains.

This was predicted for *re-encoding* but not anticipated for *learning*. In v6, learning a deep feature by gradient descent needs an initial seed above a threshold, which is the same object as $\varepsilon_z^*$. The rest of the study starts from the closed-form base model, written in the base code.
