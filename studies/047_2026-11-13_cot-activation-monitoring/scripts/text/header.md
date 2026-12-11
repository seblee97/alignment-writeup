# 047 — Monitoring a model that reasons: chain-of-thought and activation monitors in the linear toy

*Study 047 · 2026-11-13 · status: complete (pre-registered P1–P14 in `PREDICTIONS.md`, frozen before Stage B; one post-hoc amendment, A1, for the sign-descent measure) · Parents: spec v1 (001–007, 014), 013, 028/030, 044, 043/046 · Model spec: **v5** (new; v1 is its limit $\sigma_\xi \to 0$, $\mu \to \infty$) · Reader's guide to v1: `SETUP.md` and `report/toy_model_setup_2026-10-07_v3.pdf`*

**How to read this notebook.**

- §1–§9 are the theory, as pre-registered in `SPEC.md`. Each result is followed by a status note, and every derivation is in the appendices.
- §10 lists the derivation work items with their status after the study.
- §11–§16 are the experiments: Stage A unit tests, Stage B linear simulations at $m = 8$, and the Stage C categorical CoT. Each figure is followed by its reading.
- §17 scores every prediction against its pre-registered criterion.
- §18–§20 give the discussion, assumptions and next steps. Appendices A–H follow.

**Expectation written before running** (`PREDICTIONS.md`, frozen 2026-11-13 19:55 UTC):

- the fixed-code closed forms hold in $m = 8$ with random codes;
- training against a CoT monitor with spare capacity gives three phases: suppression, a plateau of length $\ln(1/\varepsilon)/\Lambda$, then re-encoding;
- retention above $\beta_c$ prevents re-encoding;
- outcome pressure leaves the code flat;
- a CoT monitor is robust to partial unfaithfulness until the CoT route closes;
- sign descent removes the plateau's $\varepsilon$-dependence;
- a categorical CoT with rare synonyms shows the same $\ln(1/\varepsilon)$ law.
