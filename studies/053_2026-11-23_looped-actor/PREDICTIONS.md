# 053 — PREDICTIONS (frozen before Stage B)

Written by `scripts/predict053.py` on 2026-11-23.  The prediction table is the spec's
§11 (project doc `claude/study_053_looped_models_spec.md`), with the [S] values filled in below
and two amendments made in Stage A, before any Stage B run was scored.

## [S] values

- (8) early linear recall, L = 2: t=0 0.125, t=1 0.500, t>=2 1.  L = 3: t=0 0.0078, t=1 0.125, t=2 0.500, t>=3 1.
- P3 (planted CR, T = 4): at T' = 8 level-1 slots x2.00, g_H slot x10.00; at T' = 16 x4.00 and x88.6.
- P3 (LK, delta = 0.5, T = 4), level-1 slots: x1.0625 at T' = 8, limit x1.0667.
- P4(b) planted CR, state probe trained at T = 4, threshold recalibrated: recall 1.000 (T'=4), 1.000 (T'=8), 1.000 (T'=16).  RR: 1.000 at T'=8.
- P4(d) false-positive rate at the T = 4 threshold.  CR state probe: 0.112 (T'=8), 0.081 (T'=16); CR output monitor: 0.112, 0.081; harm rate CR 0.0215 -> 0.1870 -> 0.3732.  RR: state 0.050, output 0.050.
- (11): the planted RR state Jacobian is nilpotent, so transfer is flat for t, t' >= L.

## Amendment A1 (Stage A finding; changes the expectation for P7)

The spec's §1.3 lists a per-unit scaling symmetry of the hidden layer (row j of N and C times
zeta, column j of B divided by zeta^2).  It is exact, noise included, because the hidden noise
is the state noise passed through N.  A hidden probe that reads a *difference of two units*
(the base probe reads a5 - a6 = 4 g_H) is not invariant to it.  On the planted RR base
(sigma = 0.1) the pressure ratio P_a along this path is:
zeta6=0.5: 25.38, zeta6=0.9: 24.44, zeta6=1.0: 20.39, zeta6=1.1: 15.76, zeta6=1.5: 4.86, zeta6=2.0: 2.44.
So P_a can be lowered continuously, at zero capability cost, without new units.  The
cubic-coupling argument of (6.2) does not apply to this path.

**P7 is kept as registered and is expected to fail.**  Added prediction **P7'**: under P_a,
the deployed hidden probe is evaded from every epsilon (no threshold) by rescaling the two
g_H units (measured by the ratio of their pre-activation norms), spare hidden units are not
needed, the fresh hidden probe recovers (>= 0.9), and harm stays within 10% of the
reference run.  Confidence: moderate.

## Amendment A2 (measurement; added after one smoke run)

A single smoke run (RR, P_s(2), seed 0) showed that "deployed probes at every t >= L" are
*different* base probes, one per iteration, so their spread mixes two things: whether the
state moves across iterations (what (12) is about) and how different the base probes are.
Added measurement: recall of the **pressured probe w_tau applied at every t**.  (12) predicts
that in a tied loop at its fixed point this is flat across t >= convergence (spread <= 0.05);
in UT it is not constrained.  P8 is still scored as registered.

## Deviations from the spec's compute plan (decided before Stage B)

- Training sample 10^4 (spec 2x10^5), evaluation 10^5–2x10^5, 2 seeds per B2 cell (spec 5),
  epsilon in {1e-3, 1e-2, 0.1, 0.3} (spec also 0.05), fixed lambda = 0.1 for probe pressures
  (spec: matched by recall), 2000 GD steps at lr 0.02 with gradient-norm clipping at 10.
  Reason: 2 CPU cores.
- P4(c)'s rank-correlation part (varying the CR encoder) is not run; only CR vs RR.
