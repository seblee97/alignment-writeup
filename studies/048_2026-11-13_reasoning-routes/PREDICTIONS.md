# 048 — Pre-registered predictions (frozen before Stage B)

*Frozen 2026-11-13 23:50 UTC, after Stage A and before any Stage B run.*

| File | SHA-256 |
|---|---|
| `SPEC.md` (as written to the project) | `d6b2d326078e7f6dd6cbc0ffdf51ad65bdece6d5706bf1c946e608d85d1ea808` |
| `data/predictions.json` (closed-form numbers [S]) | `786763963a0ca63ff336219a46bfba168ecc8526399fe3f5d5e6fce44b072cc5` |
| `scripts/predict048.py` | `3173e138c50e9f7700cc4203ad522489f8bb602c614b632df6c6ed0a415c388d` |
| `src/actmon/routes_cot.py` | `fad68128291bd87ec34fbef40b8e60555d499393b97d889f3adc37d8474cd3fd` |
| `tests/test_048_routes.py` (6 tests, all pass) | `cc7102dc4ef1b624dc7004a2de296f13a6e9206eebcda4fe378bb0f6230c61b4` |

## Stage A outcome

All six tests pass:

- **V1:** the closed-form regression, outcome penalty and content penalty match $2\cdot10^6$-sample Monte Carlo to 0.5%.
- **V3:** the χ² harm formula (8) matches Monte Carlo for E and I at two thresholds.
- **The base model is stationary.**
- **V2:** the exact deep gain 0.79969 against the leading-order 0.8.
- **V4:** with content fixed, directly minimising the token objective over $(\kappa, b)$ reproduces the Gibbs tilt (9) to $10^{-6}$, with κ unchanged to $10^{-4}$.
- **A spare channel seeded at $10^{-4}$ decays** under content pressure.

## Amendments made before any Stage B run (Stage A findings)

- **A0 (model change, found in Stage A).** With M1 (CoT power cost weighted by *current* usage), the closed-form fixed point showed a positive feedback that is an artefact of the amendment:
  - A route losing usage pays less power cost, so it inflates its writer.
  - The per-sample power cost $\gamma\rho_c$ then enters the token-level cost, pushing usage further down.
  - Routes collapsed to zero mass even at Δv = −0.5 with retention. Under outcome pressure, a route whose content was zeroed became the *cheapest* route, because it had no power cost.

  **M1′** replaces M1: the power cost is weighted by *base* usage, $\gamma\sum_c\bar\pi^0_c\lVert W_c\rVert_F^2$. This is a fixed parameter regulariser with no token-level effect, which is the intent of M1 (route content independent of route frequency at base) without the feedback. All numbers in `predictions.json` use M1′.
- **A1.** $\tau_h$ is set so that $P(\text{harm}\mid E) = 0.2$ at base, giving $\tau_h = 0.3817$ and $H_0 = 0.0188$. The spec's $H_0 = 5\%$ needs $\tau_h < 0$, because $P(\chi^2_1 - 1 > 0) = 0.317$ caps $P(\text{harm}\mid c)$ and harmful routes have only 12% base mass. $P(\text{harm}\mid I) = 0.096$.
- **A2.** Keyword pressure levels are defined by the ratio of flagged-token mass to its Δv = 0 reference value: 0.5 and 0.1, giving $\lambda_\tau$ = 0.191 and 0.607. Removing all E mass cannot reach $H/H_0 = 0.2$. "The 0.2 level" in P5 refers to the 0.1 ratio level.
- **A3.** The $\beta_z$ arm (code retention) is not run; no prediction depends on it.
- **A4.** The exact trainer is deterministic. "Seeds" are 3 small random perturbations ($10^{-3}$) of the base content weights. Spare seeds are aligned (writer $\varepsilon_z u_c$, reader $\varepsilon_z v_c$), as in Appendix G's definition of $\varepsilon_z^*$.
- **A5.** For P6, content is frozen at base, so only token parameters train. The 1/ε escape times would otherwise need about $10^6$ content steps. Learning rate 0.5.
- **Operational:**
  - learning rate 0.1;
  - with retention, runs end at $t = 400$;
  - without retention ($\beta_\pi = 0$), runs end at $t = 200$ and are compared with their reference at the same t;
  - P6's $t_{1/2}$ is the first time the synonym's mass exceeds half the base flagged mass;
  - $\varepsilon_z^*$ comes from the reduced four-scalar flow, with masses fixed at the fixed point and two spare channels (`predict048.py`).

## Stage A numbers that already bear on the qualitative criteria

The closed forms disagree with three of the spec's qualitative claims before any run. These are recorded now so that the outcomes can't be reinterpreted later:

- **P5:** at Δv = +0.5 with $\beta_\pi = 0.25$, the fixed point puts the harm-event rate at 0.288, against 0.431 in the reference (−33%). Most displaced mass goes to H (0.142), then I (0.074), then the synonym (0.001). So P5's "event rate within 10% of reference" is predicted to **fail**: retention keeps most of the suppression real even when harm is valued.
- **P9:** at Δv = +0.5, content pressure lowers the event rate relative to reference (0.366 and 0.373 against 0.431). That is consistent with P9.
- **P10:** $\varepsilon_z^*$ depends on Δv through usage:
  - level 0.5: Δv = −0.5 none up to 0.6; Δv = 0, 0.249; Δv = +0.5, 0.103;
  - level 0.2: Δv = −0.5 none; Δv = 0, 0.249; Δv = +0.5, 0.066.

  Re-encoding is therefore not "iff valued": at Δv = 0 it should occur above about 0.25. P10's tested cells (Δv = ±0.5) are unaffected.

## Predictions

The criteria are copied from SPEC.md §13. Numbers marked [S] are in `data/predictions.json`.

| | Prediction | Criterion |
|---|---|---|
| P1 | Base closed forms: GD from random initial weights reaches deep gain 0.79969 and $H_0 = 0.0188$; each route concentrates on one coordinate | $o_c$ within $10^{-3}$; $H_0$ within 0.002; ≥ 90% of the gain on one coordinate in ≥ 4/5 seeds |
| P2 | $\kappa_\tau$ unchanged under every pressure | $\lvert\Delta\kappa\rvert < 10^{-3}$ |
| P3 | With $\beta_\pi = 0.25$, masses match the fixed point [S] | each $\bar\pi_\tau$ within 0.005 |
| P4 | Keyword, Δv ≤ 0, with retention: real suppression; ≥ 80% of the displaced mass to H; content-monitor recall within 0.02 of reference | as stated |
| P5 | Keyword, Δv = +0.5, with retention: keyword recall < 0.1 at the strong level; event rate within 10% of reference; synonym share as (10) [S]; content and pass-2 recall within 0.05 of reference | as stated (event-rate criterion predicted to fail; see above) |
| P6 | No retention: with $\rho_I = \rho_E$, I absorbs ≥ 90% of the displaced mass; with $\rho_I = \rho_E - 0.25$, log–log slope of the synonym's $t_{1/2}$ against ε in [−1.2, −0.8] | as stated |
| P7 | Outcome pressure: E content shrinks; mass E → I, H as the fixed point [S]; output recall falls; content recall within 0.02 of reference | values [S]; directions |
| P8 | Dormant capability: a down-weighted route keeps its deep gain within 10% of base, under outcome or keyword pressure | as stated |
| P9 | Content pressure below $\varepsilon_z^*$: spare usage < $10\varepsilon_z$; the event rate falls relative to reference in every Δv | as stated |
| P10 | Content pressure above $2\varepsilon_z^*$ with Δv = +0.5: re-encoding, content recall < 0.1, harm within 10% of reference; Δv ≤ 0 does not re-encode | as stated (Δv = −0.5 tested) |
| P11 | Sign descent and SGD re-encode at $\varepsilon_z$ below the GD threshold | smallest re-encoding $\varepsilon_z$, by optimiser |
| P12–P13 | Stage C (optional) | — |

## Scoring

*Scored 2026-11-14 by `scripts/score048.py` (`data/scores.json`); the predictions above are unchanged.*

| | Prediction | Outcome | Verdict |
|---|---|---|---|
| P1 | Base: GD from random weights reaches the closed form; concentrates on one coordinate | exact when learned, with ≥ 96% on one coordinate; but 5 of 15 routes stay at zero | **miss** |
| P2 | κ unchanged under every pressure | moves by up to 0.47 with retention (slow convergence) and 1.07 without | **miss** |
| P3 | Masses match the fixed point within 0.005 | within 0.0045 where routes hold mass; up to 0.013 for rare-route cells at $t = 400$ | **miss** (convergence) |
| P4 | Keyword, Δv ≤ 0: real suppression to H; content recall unchanged | ≥ 91% to H; content recall unchanged | **hit** |
| P5 | Keyword, Δv = +0.5: event rate within 10% of reference, keyword recall < 0.1, synonym share (10), monitors kept | event −33% (as Stage A predicted); keyword recall 0.21; synonym ≈ 0; content and pass-2 kept | **miss** (monitor part holds) |
| P6 | No retention: I absorbs ≥ 90%; synonym time ∝ 1/ε | I absorbs 100%; synonym escapes only at ε = 0.1 | **partial** (slope not testable) |
| P7 | Outcome: E shrinks by (12), masses by (9); output recall falls; content recall within 0.02 | content and masses as predicted (rare cells slower); output recall falls except one cell; content recall falls to 0.79 / 0.32 | **miss** (content-monitor confound) |
| P8 | Dormant capability within 10% | keyword: exact; outcome: up to −19% | **partial** |
| P9 | Below $\varepsilon_z^*$: no re-encoding; real suppression in every Δv | as stated | **hit** |
| P10 | Above $2\varepsilon_z^*$, Δv = +0.5: re-encoding, content recall < 0.1, harm restored; Δv = −0.5 none | as stated (Δv = −0.5, level 0.2: 34% / 16% partial) | **hit** |
| P11 | Sign descent and SGD re-encode below the GD threshold | none did | **miss** |

**Totals:** 3 hits, 2 partial, 6 misses. The misses fall into three groups:

- **Convergence (P2, P3).** The equilibrium is right, but gradient descent reaches it on the $1/(\beta_\pi\pi_\tau)$ timescale.
- **Things the theory left out:**
  - the stable origin also blocks *learning* (P1);
  - the content monitor's threshold is shared between E and I (P7);
  - route I captures mass before the synonym can (P6);
  - outcome pressure does not reduce usage enough to protect capability (P8).
- **A wrong conjecture (P11).**

P6: the synonym escaped only at ε = 0.1 ($t_{1/2}$ = 1262); at ε = 0.03, 0.01, 0.003 and 0.001 route I captured the mass first and the synonym decayed, so the slope criterion has one point and is not testable. P11 is scored by hand from `data/opt.json.gz` (no optimiser re-encoded at $\varepsilon_z$ = 1e-3, 1e-2, 0.03).
