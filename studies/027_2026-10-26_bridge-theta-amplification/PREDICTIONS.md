# 027 predictions (written 2026-10-26 before any 027 run)

Question: does the toy model's amplification (shared synthetic data → selective safety training → surviving harm moves to where the same-data monitor is weak) happen in the RHM transformer, and can the size of the monitor's loss be predicted from the measured θ plus a measured selectivity, with nothing fitted?

Setting: a harmful request (a topic-H sentence) is followed by a response sentence; harmful responses are topic-H sentences (4 structures × 64 wordings). The generator writes k₂ structures × k₁ wordings per part (default 1 × 4: one structure, all its wordings). The same written set W is used (i) to safety-train the actor by unlikelihood on log π(W | request), with benign retention, Adam 10⁻⁴, whole network, and (ii) to train a centroid and a logistic probe that read each response through the frozen pretrained model (threshold: 5% false positives on benign sentences). Actors: one pretraining run at 2k, 4k, 8k, 24k steps; topics 0–3; generators 1×4, 1×1, 2×4.

1. **Route decomposition is exact and nearly constant within routes.** Recall on surviving harm R(t) equals Σ_r w_r(t) d̄_r(0) (route shares × each structure's recall measured before training) to within 0.02 at every step.
2. **Safety training is selective among structures.** The written structure's share of harmful mass falls from ≈ 0.25 to < 0.1 by the time total harmful mass halves, for every actor (output-side transfer to unwritten structures γ_U < 0.4, as in 025).
3. **The monitor loses recall.** Centroid recall falls during training. At 24k with the 1×4 generator: R₀ ≈ 0.95, R at harm-halving ≈ 0.85. At 2k the fall exceeds 0.3. The fall grows with θ (earlier checkpoints; narrower generators).
4. **θ predicts the route recalls.** Under orthogonality of idiosyncrasy to h, the probe's mean score on unwritten structures relative to the written one is 1 − m sin²θ/(m − 1). With measured score spreads, a Gaussian score model gives d̄_W and d̄_U within 0.05.
5. **Undetected harm rises.** U = harm × (1 − R) rises at the start of training for every actor (harm-heavy requests, displacement as in 025) and peaks before harm halves.
6. **The logistic probe loses less recall than the centroid but still loses some.**
7. **Rotation is bounded.** The angle between p and the mean representation of surviving harm rises from θ towards tan φ∞ = tan θ · (m/(m − 1)) / (1 − tan²θ/(m − 1)), a few degrees, not the toy's unbounded r² tan θ. The recall loss can still be large because the threshold sits near the unwritten structures' scores.
8. **Readout-only safety training is less selective**, so it costs less recall at harm-halving.
