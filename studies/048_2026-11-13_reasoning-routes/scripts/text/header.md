# 048 — An actor that commits: monitoring sampled reasoning routes when the CoT is necessary

*Study 048 · 2026-11-13/14 · status: complete (pre-registered P1–P11 in `PREDICTIONS.md`, frozen before Stage B; Stage C not run) · Parents: model note `note_model_v6_2026-11-13.md` (spec v6), 047, 013/038/045, 021 · Model spec: **v6** (new; with amendment M1′ found in Stage A)*

**How to read this notebook.**

- §1–§10 are the theory as pre-registered in `SPEC.md`, with the Stage A amendment M1′ noted where it changes something.
- §11–§17 are the experiments, each figure followed by its reading.
- §18 scores every prediction against its pre-registered criterion.
- §19–§21 are the discussion, assumptions and next steps. Appendices follow, with Appendix H for the Stage A amendment.

**What was expected before running** (`PREDICTIONS.md`, frozen 2026-11-13 23:50 UTC):

- the closed forms (deep soft threshold, χ² harm, Gibbs tilt) describe the trained model;
- keyword pressure gives real suppression when harm is not rewarded and displacement to the implicit route when it is;
- content pressure is real suppression unless an alternative encoding is already in partial use above a seed threshold $\varepsilon_z^*$;
- adaptive or noisy optimisers lower that threshold.

The Stage A closed forms already predicted that one qualitative claim (P5's event rate) would fail.
