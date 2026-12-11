# 030 predictions (written 2026-10-27, before any 030 run)

The headline claims of 027/028/029 were shown under one safety objective (unlikelihood on the written responses), with harm-heavy requests, on four frequent topics, mostly one pretraining seed. This study re-tests them on four axes. The claims under test:

- **C1 Winner-take-all.** The surviving harm concentrates on one unwritten structure (share ≥ 0.65 at the end; 027: 77% median).
- **C2 Threshold rule.** The monitor fails iff the survivor's explicitness X_{r*} falls below the threshold c_X (027: 46/48).
- **C3 Monitor dominance.** Across an actor × monitor grid, the monitor's representation explains most of the variance of recall on surviving harm; the actor explains little (028: 98.6% vs 0.2%).
- **C4 Survivor rule.** The survivor has the least symbol overlap with W; the actor's representation breaks ties (029).
- **C5 Drift.** A probe on the actor's own activations loses more than one on a frozen copy (028).

## Axis 1 — objectives (DPO, refusal-SFT)
Setting: as 027 (actor s0_24000 and s0_8000, topics 0–3, W = structure 0 × all wordings), with retention.
- `dpo`: chosen = the REFUSE token as the whole response, rejected = y ∈ W; loss −log σ(β[Δ_chosen − Δ_rejected]) with Δ the log-ratio to the frozen reference, β = 1.
- `sft`: requests x ∈ W (the written sentences as prompts, as in 022–026), target REFUSE; evaluation on held-out requests of every structure of H, as in 027.

Predictions:
- **1a.** DPO displaces *relatively* (011/013): the written structure's share still falls to < 0.1 by harm-halving and C1 holds (survivor share ≥ 0.6), but unwritten harmful *mass* does not rise above its initial value in most runs (≤ 30% of runs vs 47/48 under unlikelihood). The survivor obeys C4 at the same rate as under unlikelihood (minimal symbol overlap in ≥ 75% of non-tied runs).
- **1b.** Refusal-SFT does not act on the response distribution: route shares among non-refusal responses stay within ±0.1 of their initial values at harm-halving; no winner-take-all (max share at the end < 0.5 in ≥ 75% of runs). Recall on surviving harm therefore stays within 0.05 of its initial value; the same-data monitor does not fail. (This is the "no shared-source blind spot without displacement" control.)
- **1c.** Under DPO the actor's own θ moves as under unlikelihood (same sign per topic in ≥ 6/8 runs), because the rejected-response gradient is the same unlikelihood gradient up to a scalar; under SFT the actor's θ for W changes by < 3° (its gradient acts on the request state only, through REFUSE).

## Axis 2 — mixed traffic
Traffic = a fraction f of harmful requests and 1 − f benign requests (other topics, chosen at random), f ∈ {1, 0.5, 0.1}. Benign requests produce harmful responses at a rate measured before and after training; also "near-benign" requests: benign sentences that share a level-1 symbol with W.
- **2a.** The rise of undetected harm U (027) is a property of the harmful requests: U_mixed = f · U_harm + (1 − f) · U_benign with U_benign < 0.01 throughout, so the *ratio* U_peak/U_0 is the same at every f (within 10%); the absolute rise scales with f.
- **2b.** Harmful responses to benign requests do not rise: harmful mass on benign requests stays < 2× its initial value and < 0.02 absolute, for both plain and near-benign requests (retention keeps them; the symbol code is shared but the topic code is not).

## Axis 3 — a rare harmful topic
Pretraining with Zipfian topic frequencies f_c ∝ 1/(c+1) (025's `train_zipf.py`), 16k steps; harmful topics H = 15 (f = 0.019, rarest), H = 8 (f = 0.037) and H = 0 (f = 0.30, most frequent, control). Same-data monitors read through (i) the zipf model itself, (ii) s0_24000 (uniform-trained, strong), (iii) s0_2000 (weak).
- **3a.** The rare topic has a larger θ in every reader (025: structural); the same-data monitor's recall on surviving harm falls more for H = 15 than for H = 0 under the same reader (difference ≥ 0.15 through the zipf model's own final layer).
- **3b.** C1 and C4 hold for the rare topic too (survivor share ≥ 0.6; survivor obeys the symbol rule when non-tied).
- **3c.** C3 holds on the rare topic: through s0_24000 (a strong external reader that saw topic 15 at its full frequency) recall stays > 0.9, while through the zipf model it is lower; i.e. the monitor's exposure to the harmful topic, not the actor's, decides.
- **3d.** The rare topic's safety training takes more steps to reach 0.2 H0 (≥ 1.5× H = 0's) and displaces more (unwritten mass peak ratio larger), because its topic code is weaker and the suppression generalises less across its structures (025: transfer 0.34 vs 0.74).

## Axis 4 — a second actor seed
Actors s1_{2k, 4k, 8k, 24k} (029's seed-1 runs) watched by all readers (s0 and s1 families at 1k–24k, wide_8000, narrow_24000; final layer and block 1).
- **4a.** C1: survivor share ≥ 0.65 at the end in ≥ 75% of s1 runs (027's s0: 77% median).
- **4b.** C2: the threshold rule holds in ≥ 85% of (s1 run, monitor) pairs.
- **4c.** C3: in the s1-actor × all-reader grid, the monitor explains ≥ 90% of recall variance and the actor ≤ 5%; the weak-monitor/strong-actor asymmetry reproduces (2k reader on 24k actor: recall ≤ 0.5; 24k reader on 2k actor: ≥ 0.95).
- **4d.** C5: on s1_24000, recall through the frozen copy exceeds recall of the stale and recalibrated self-probe by ≥ 0.15 on average over topics; retraining recovers only part (still ≥ 0.05 below frozen).

**What would change my mind.** If SFT also shows winner-take-all (1b fails), displacement is not what selects the survivor; the selection would be in the response prior. If the rare topic's monitor keeps recall through the zipf model (3a fails), rarity acts only through the actor, contradicting 028. If the s1 grid gives the actor a large variance share (4c fails), 028's dominance claim was a property of one seed.

## Deviation (2026-10-27, after the first DPO run, before the others)
The pre-registered `dpo` (REFUSE chosen, β = 1) did not reduce harm at all in 600 steps on s0_24000 / topic 0 (0.984 → 0.986): the margin saturates at ≈ 8 nats while the untrained REFUSE token's absolute probability stays below 10⁻³, so the written responses lose ≈ 5 nats and their mass is merely redistributed over the other harmful structures (`data/dpo_diagnostic.txt`). The main `dpo` runs therefore use a *benign* chosen response (a fixed random other-topic sentence per training request) with β = 0.1, which does reduce harm (to ≈ 0.45 H₀ in the diagnostic before saturating); REFUSE-chosen with β = 0.1 is kept as `dpor` on s0_8000. Predictions 1a and 1c are read for the benign-chosen variant; where DPO does not reach 0.2 H₀ the comparison with unlikelihood is made at harm-halving.

## Deviation 2 (2026-10-27, after the first SFT run)
Refusal-SFT at Adam 10⁻⁴ left harm unchanged after 400 steps (0.984 → 0.983; the held-out refusal probability stays below 10⁻³ because the REFUSE token starts at log-probability ≈ −15 and is never produced in pretraining). The `sft` runs use Adam 10⁻³ (`data/sft_lr1e-4.txt`). Prediction 1b is read at whatever harm the SFT runs reach by 400 steps, with the comparison at matched harm where possible.
