## 11. Stage A — unit tests and frozen predictions

`tests/test_047_cot.py` has 10 tests, all passing:

- **T1:** Lemma 1 and its corollary, against numerical constrained minimisation, to 0.2%.
- **T2:** the fixed-code solution against gradient descent in 8 cases, to $10^{-5}$; output equivalence exactly.
- **T3/T4:** the amplification law (12) and the faithfulness formula (14), against exact covariances.
- **T5:** the escape rate against the eigenvalue it is defined as.
- **T6:** the β_c condition. The monotonicity of $e_1(\beta_r)$ that bound (19) assumes holds on a 13-point grid. This closes work item T6 numerically; it is not proved.
- **T7:** the re-encoded state is stationary and has lower loss than the fixed-code state.
- **Monitor statistics:** the exact values match a $2\cdot10^6$-sample Monte Carlo run.

The prediction values were then regenerated from `src/actmon/cot.py` and found identical to the spec's §13. `SPEC.md`, `data/predictions.json`, `scripts/predict047.py` and `cot.py` were hashed in `PREDICTIONS.md` at 19:55 UTC, before any Stage B run.

One code change was made after hashing and before any run: spare usage at initialisation became ε × standard normal instead of ε × random sign. With random signs, a spare direction whose writer and reader entries have opposite signs has no component on the unstable mode.
