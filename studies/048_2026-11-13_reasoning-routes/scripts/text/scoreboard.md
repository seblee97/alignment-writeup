## 18. Scoreboard

Every prediction, scored against its pre-registered criterion (`data/scores.json`, `scripts/score048.py`):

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
