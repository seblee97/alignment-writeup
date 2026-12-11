## 17. Scoreboard

Every prediction, scored against its pre-registered criterion (`data/scores.json`, `scripts/score047.py`). The tolerances were set in `PREDICTIONS.md`.

| | Prediction | Outcome | Verdict |
|---|---|---|---|
| P1 | Output equivalence, U vs F | $6\cdot10^{-9}$ (7 valid points) | **hit** |
| P2 | Outcome pressure, F/S: values, switch-off | all within $5\cdot10^{-7}$; $o_p = 3\cdot10^{-6}$ | **hit** |
| P3 | U: shares; $\rho_z/\rho_y > 0.99$ until closure | shares exact; ratio 0.65 at $0.9\times$ closure | **miss** (§12) |
| P4 | CoT pressure, F: values, switch-off, no mixing | exact | **hit** |
| P5 | S: three phases, slope $1/\Lambda$, finals | slopes within 1.1%; finals exact | **hit** |
| P6 | Retention threshold β_c | partial re-encoding at $0.8\beta_c$, none at $1.2\beta_c$ | **hit** |
| P7 | Outcome pressure, full batch: no re-encoding | spare $\le 2.2\cdot10^{-5}$ | **hit** |
| P7b | Minibatch drift; slope 0.7–1.3; capped by retention | drift ×1100, capped; slope 1.67 | **partial** (slope missed) |
| P8 | Combined pressure: $H/H_0$ 0.489 / 0.477, $\rho_z = 0$ | exact | **hit** |
| P9 | CoT pressure, U: values; time to 90% $\le 2$ | values exact; 2.9 / 7.9 | **partial** (timing missed) |
| P10 | US: bypass peak and return; slope | peaks within 0.7%; slope within 2.8% | **hit** |
| P11 | Activation probes: refitted / frozen; bound | as predicted (frozen 0.004–0.021) | **hit** |
| P12 | Sign descent: no $\varepsilon$-dependence | pre-registered measure undefined in 45–80% of cells; under A1, ×1.01–1.03 | **not testable as registered; supported under A1** |
| P13 | θ_z = 10° values | exact | **hit** |
| P14 | Categorical CoT: $\ln(1/\varepsilon)$ law | take-over only for ε ≥ 0.03; time grows faster than $1/\varepsilon$ | **miss** |

**Totals:** 10 hits, 2 partial, 2 misses, 1 supported only under a post-hoc measure.

The hits on closed forms are close to exact, to $10^{-7}$ or better. That is expected: the theory gives exact stationary points of the same loss, and the runs check the algebra and that gradient descent selects those points. The informative outcomes are the dynamical predictions (P5, P6, P10, P12), which hit to 1–3%, and the three misses, each of which corrects a claim.
