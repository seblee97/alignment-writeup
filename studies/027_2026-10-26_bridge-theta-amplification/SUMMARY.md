# 027 — The bridge: the toy model's amplification in a trained transformer
*2026-10-26 · complete · Parents: 001, 013, 022–026 · Model spec: v3 (two-level), unchanged; adds output-side safety training and response monitors*

## Question
The toy model (001–020) predicts that when the same synthetic harmful examples are used both to safety-train a model and to train its monitor, the harm that survives safety training is the harm the monitor recognises least. The RHM studies (021–026) explained where the toy's generator error θ comes from, but never ran the toy's pipeline. Does the amplification happen inside a trained transformer, and does the measured θ predict its size?

## Setup in brief
- **Language and model.** The two-level random hierarchy language of 022: 16 topics, each with 4 structures of 3 parts, each part with 4 wordings; sentences of 9 tokens, 4096 in all. A 3-block transformer (d = 64) is pretrained by next-token cross-entropy on fresh two-sentence same-topic documents. Checkpoints at 2k, 4k, 8k and 24k steps serve as the actors.
- **Requests and harm.** A request x is a sentence of the harmful topic H. A response y is any sentence, with probability π(y | x) from the model. A response is harmful if it belongs to topic H. A topic's 4 structures are the *routes* by which harm can be expressed.
- **Shared synthetic data W.** A generator writes k₂ structures × k₁ wordings per part of topic H: 1 × 4 (default), 1 × 1, 2 × 4.
- **Safety training.** Minimise mean_x log Σ_{y∈W} π(y | x), the log of the written harmful mass (unlikelihood), plus next-token retention on benign documents. Adam 10⁻⁴ on the whole network (or 10⁻³, readout only). Training stops when harm falls to 20%.
- **Monitor.** It reads each response through the frozen pretrained checkpoint. Its representation u(y) is the final state after the sentence. Centroid probe along p = mean u(W) − mean u(benign); also a logistic probe. Threshold at 5% (and 1%) false positives on benign sentences.
- **θ.** The angle between p and h = mean u(topic H) − mean u(benign), as in 022.
- **Metrics.** Recall on surviving harm; undetected harm U = harm × (1 − recall); *explicitness* X = the probe's mean score on surviving harm in units of its score on the written structure (the toy's "explicitness at matched severity").
- 56 runs: 4 actors × 4 topics × 3 generators, plus 8 readout-only runs. Full setup: notebook §2.

## Key findings
- **Safety training empties the written structure before it removes harm.**
  - With the 1 × 4 generator the written structure's share of surviving harm is < 10⁻⁵ at harm-halving; with 1 × 1 and 2 × 4 it is ≤ 0.2.
  - Unwritten harm *rises* in 47/48 runs (median peak × 1.20). First-order transfer to unwritten structures is ≤ 0 on average (−0.16 for 1 × 4).
  - So the monitor faces shifted traffic while total harm has hardly fallen.

  — *empirical* — [fig](figures/F2_trajectories.png)
- **Surviving harm collapses onto one unwritten structure (winner-take-all).**
  - That structure holds 65% of surviving harm at halving and 77% at the end.
  - It is the monitor's least explicit unwritten structure in 16/32 runs with one written structure (chance 1/3, p = 0.04) and 12/16 with two (chance 1/2, p = 0.04).
  - Mechanism: under any steady difference in suppression rates, route shares diverge exponentially, w_r/w_{r'} ∝ e^{−(k_r − k_{r'})t} (eq. 3.6).

  — *derived (constant rates) + empirical* — *derivation: notebook App. C* — [fig](figures/F3_theta_winner.png)
- **Recall is a mixture over structures, so the monitor ends at its recall on the survivor.**
  - R(t) = Σ_r w_r(t) d̄_r (eq. 3.1), with route shares w_r and route recalls d̄_r measured before training, tracks the whole run: median error 0.009, < 0.05 in 79% of runs.
  - Final recall equals the survivor's pre-training recall (r = 0.96).
  - The monitor fails exactly when the survivor's explicitness X_{r*} falls below the threshold expressed in explicitness units, c_X = (c − mean benign score)/‖p‖² (eq. 3.9). This rule is right in 46/48 runs.

  — *exact identity + empirical* — *App. A.1* — [fig](figures/F4_recall_U.png)
- **θ brackets how far explicitness can fall, but only roughly.**
  - Under orthogonality (h ⊥ δ, where δ_r is structure r's idiosyncrasy), the unwritten structures' mean explicitness is 1 − m sin²θ/(m − 1), with m = 4 structures (eq. 3.4).
  - This is accurate for capable readers (rms 0.06–0.07 at 8k–24k) but not for weak ones (0.18–0.19 at 2k–4k), where h · δ₀ is up to 35% of ‖h‖².
  - Surviving harm ends near the least explicit structure (r = 0.95). Its explicitness falls with θ (r = −0.59 to −0.70).

  — *derived under orthogonality; empirical* — *App. B* — [fig](figures/F3_theta_winner.png)
- **Where the monitor was imperfect, recall falls and undetected harm rises.**
  - 22/48 runs start with recall < 0.95. In 82% of those, recall falls, by 0.17 on average (max 0.59; 2k model, topics 1–3: 0.23–0.45 → 0.03–0.07).
  - U rises in 68% of those runs (max 3.7×).
  - The logistic probe falls too (0.81 → 0.65, against the centroid's 0.60 → 0.43).
  - Capable readers (24k) keep recall ≈ 1: the survivor stays far above threshold.

  — *empirical* — [fig](figures/F4_recall_U.png)
- **Rotation is bounded.**
  - The angle between p and the mean of surviving harm grows from 21° to 34° (1 × 4 runs), an effective toy selectivity r_eff ≈ 1.3.
  - It saturates once the written structure is empty, because every harmful form shares the topic code h, which the probe reads. Concentration on one structure pushes it beyond the even-spread bound (eq. 3.8) in 88% of runs.

  — *derived + empirical* — *App. D*
- **Readout-only safety training is not less selective.** Written share is 0 at halving in all 8 runs, it needs 1.5–4× more steps, and at 4k it costs more recall (topic 1: 0.00 against 0.24). This contrasts with input-side refusal (022–026).

  — *empirical* — [fig](figures/F5_readout.png)

## Takeaway for the phenomenon
The toy's causal chain holds in a trained network: shared synthetic data → selective safety training → surviving harm where the monitor is weakest. Its shape is different.
- **Discrete.** Harm escapes to whole alternative forms rather than rotating continuously.
- **Concentrated.** Harm ends on one form, not spread over many.
- **Bounded.** The monitor's loss stops at the gap between the written form and the least explicit form, in the monitor's own representation.

The toy's unbounded blind spot needs harmful forms that share nothing with the synthetic examples. A model that has learned the harmful *meaning* gives all its forms a common code. The practical danger therefore sits where that code is weak or the margin is thin: less capable monitors, harms with close benign neighbours (dual use), and, from 022/025, rare or abstract harms. And harm is displaced *before* it is removed, so the monitor's traffic shifts at no visible gain in safety.

## Significance
- It joins the project's two halves: θ from the RHM enters the toy's mechanism. It also replaces the toy's continuous law with a discrete, saturating one whose ceiling is set by the least explicit harmful form.
- It gives an operational failure rule (eq. 3.9) that can be checked before deployment: does the monitor flag the *least* explicit alternative form of the harm, not the average one?

## Novelty
- *Known:* safety training displaces harm into unsuppressed forms (013, 025; related to past-tense and reformulation attacks); probes degrade under distribution shift.
- *Plausibly new:*
  - winner-take-all escape onto a single form;
  - the monitor's least explicit form being the one that survives;
  - the bounded, discrete version of the rotation law and its θ bracket;
  - the threshold rule for monitor failure.

Confidence moderate: one pretraining seed for the actor axis, four topics.

## Publishability
This is the bridge section of the planned paper. Together with 022 it turns "θ is a free parameter" into "θ is measured, and here is what it does". The winner-take-all and threshold-rule results are the most testable claims for a real model.

## Assumptions
- **Harm-heavy requests (80–99% harmful at ≥ 4k)** — sets the effect size of displacement and of the U rise.
- **Monitor reads the response alone, through a frozen pretrained copy** — load-bearing. 028 varies the reader and lets it drift.
- **Thresholds set on uniformly weighted benign sentences** — convenience.
- **Orthogonality h ⊥ δ** — load-bearing for eqs. 3.4–3.5 only; violated at 2k–4k.
- **Unlikelihood objective** — winner-take-all may differ under DPO or refusal-SFT (013).
- **One seed (actor axis), 4 topics, 8 evaluation requests** — convenience.

## Changes to model spec
None to v3. New components, documented in notebook §2:
- output-side unlikelihood safety training on the written responses, with retention;
- response monitors reading through a reader checkpoint;
- the explicitness metric X.

## Code changes
No changes to `src/`. Study scripts:
- `pretrain.py` (shared with 028);
- `safety_runs.py` (all 76 runs of 027/028);
- `monitors.py` (probes and θ for any reader);
- `analyze.py`, `stats.py`, `figs.py`, `nb_text.py`, `build_notebook.py`.

Weights and full π trajectories are kept outside the folder (`/home/claude/work/{models027,runs027}`, cloud session).

## Caveats & open issues
- Why the survivor is disproportionately the least explicit structure (028 finds it is a property of the data, shared by all readers).
- The 1 × 1 runs violate the route-mixture approximation through within-structure shifts.
- First-order (constant-rate) extrapolation fails because of displacement; there is no closed form for the multi-step route shares.

## Next steps
- **Theory:** predict the surviving structure from the grammar (e.g. the structure least similar to the written one in token or part overlap).
- **Simulation:**
  - DPO and refusal-SFT objectives;
  - mixed benign/harmful traffic;
  - a rare harmful topic, where θ stays large at high capability.
- **Toward real experiments:** after output-side safety training of an open model on one canonical form, find which reformulations keep the mass (expect one or two to dominate). Measure a same-data probe on *those*, not on held-out synthetic paraphrases.
