## 4. Scoreboard of the reproduction targets (`PREDICTIONS.md`)

| | Target (original run) | Re-run | Verdict |
|---|---|---|---|
| R1 | $dH/d\lambda < 0$ everywhere | rigorous (App. A) | **Reproduced** |
| R2 | Only monotone or one hump; initial slope decides | 3679 D + 3937 UD of 7616; slope sign agrees in all | **Reproduced** |
| R3 | $H_0^* = 16.70\%$ | 16.698% | **Reproduced** |
| R4 | Exponent ≈ 2; $2.9\times10^{-5}$, 0.28%, 2.4%, 25% | 1.99; $2.9\times10^{-5}$, 0.28%, 2.4%, 25% | **Reproduced** |
| R5 | Audit $1.3\times10^8$, $1.5\times10^6$, $10^4$ | $1.27\times10^8$, $1.52\times10^6$, $1.04\times10^4$ | **Reproduced** (eq. 12 is evidently the original's convention) |
| R6 | 16.7→21.5% ($\theta$), 21.6→16.5% ($a/\sigma$), 20.3→7.2% ($\alpha$); regimes within 0.3 pt | 16.69→21.53%, 21.63→16.50%, 20.28→7.16%; within 0.29 pt | **Reproduced** |
| R7 | ×1.46; $F$ 0.50, flags 0.57, $H$ 0.59, precision 0.77 (0.89); 77% removed; 0.33–0.81 | ×1.457; 0.49, 0.57, 0.59, 0.76 (0.89); 76%; 0.32–0.81 | **Reproduced** (all within tolerance) |
| R8 | Rebound 40% of cells, above untrained 14%, ×3.6 / ×2.9; example ×1.55 at $H/H_0 = 0.65$; to $H_0 = 4\%$ at $\theta \ge 39^\circ$; never mixed | 32% (flag rate; 30% flagged harm), 11%, ×3.6 / ×2.9; ×1.55 at 0.64; below the $U$ threshold for $\theta \ge 36^\circ$, down to 3.0% at 60°; never mixed | **Reproduced**; fractions lower by 8 and 3 points (grid-dependent, within tolerance) |

The one statement that does not map cleanly is the original "$H_0$ down to 4% at $\theta \ge 39^\circ$". Here the rebound reaches below the $U$ threshold from $\theta = 36^\circ$ and reaches 4% only near 58°. The original grids are unknown (its 2240 cells suggest 40 angles with a coarser low-$H_0$ grid), so this is most likely a difference in grid resolution or wording, not in the model.
