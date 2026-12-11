# 029 predictions (written 2026-10-27, before any 029 run)

Two open theory questions from 027/028, both about output-side safety training of the RHM transformer by unlikelihood on the written set W (one structure of harmful topic H, all its wordings; generator 1 × 4 unless stated), with benign retention.

## A. Which structure survives?

**Post-hoc observation (027 data, not a prediction).** Scoring the 56 runs of 027 by the number of block positions at which an unwritten structure r uses the *same level-1 symbol* as a written structure ("symbol overlap", 0–3): among the 32 runs where the unwritten structures do not all tie, the survivor has the minimal overlap in 27 (84%; chance 54%). Among ties (overlap all 0) the survivor varies with the actor checkpoint, so the grammar alone does not decide ties.

**Mechanism to derive (App. A).** log π(y | x) is a sum over positions of next-token log-probabilities. Within block i the model's state encodes (topic, the level-1 symbol A_i, the within-block prefix). Unlikelihood on W lowers the logits of W's tokens at each position; because the softmax at each position is normalised, every other token at that position gains. A structure that uses A_i^W at block i produces the same tokens from a near-identical state and is suppressed with W; a structure with a different symbol at block i produces different tokens and *gains* from normalisation. So the first-order suppression rate of structure r is, to first order,

  k_r ≈ k_H + Σ_i ( κ_i [A_i^r = A_i^W] − ρ_i [A_i^r ≠ A_i^W] ),

with κ_i > 0 (shared suppression) and ρ_i ≥ 0 (displacement gain), plus a topic-level term k_H shared by every structure. Under 027's exponential divergence of route shares, the survivor is argmin_r k_r among unwritten structures.

Predictions (pre-registered; tested on the re-run of seed-0 actors and on the new seed-1 actors at 2k, 4k, 8k, 24k, topics 0–3, 1 × 4; and on 2 × 4 where overlap is with either written structure):
- **A1.** The per-structure first-order suppression rates k_r measured at step 0 (027's `k0`, mass-weighted per structure) increase with symbol overlap: in every run, mean k over unwritten structures with overlap ≥ 1 exceeds that of structures with overlap 0 (where both exist). Correlation of k_r with overlap across all (run, unwritten structure) pairs ≥ 0.5.
- **A2.** The survivor has minimal symbol overlap in ≥ 75% of non-tied runs on the seed-1 actors (chance ≈ 54%).
- **A3.** Among tied structures (equal overlap), the survivor is the one with the *smallest first-order rate k_r* in ≥ 70% of tied runs; k_r in turn is predicted by representational similarity in the actor's own pre-training representation, the explicitness X_r = p·(h + δ_r)/‖p‖² (lower X_r → lower k_r; correlation ≤ −0.4 over tied pairs). So tie-breaks are decided by the actor's representation, which is why they vary with the checkpoint.
- **A4.** Token overlap (shared leaf tokens at matched positions) adds nothing beyond symbol overlap: its hit rate on non-tied runs is not higher than the symbol rule's.
- **A5 (first-order sign).** Zero-overlap structures have negative first-order transfer (k_r − k_B < 0, i.e. they gain mass) in ≥ 70% of (run, structure) pairs, overlapping structures positive in ≥ 70%.

## B. Why does the actor's own θ rise?

θ_A is the angle between p = mean u(W) − b and h = mean u(H) − b in the actor's own final-state representation of sentences read alone. 028 found θ_A: 22.6° → 29–30° during safety training (1 × 4, s0_24000). Decomposition: cos²θ = ‖h‖² / ‖p‖² with p = h + δ_0 + ω̄_W, so θ rises if ‖h‖ shrinks relative to δ_0 (the written structure's idiosyncrasy), or if δ_0 tilts against h, or if δ_0 grows.

**Mechanism to derive (App. B).** The first response token y_1 is predicted from the state after reading the request x alone, which *is* the probed representation u(x). The safety loss's gradient at that position moves u(x), for every topic-H request x whatever its structure, along the same vector −η (w̄_{W,1} − Σ_k p_k w_k): away from the readout rows of W's first tokens. All topic-H points translate together, so to first order h moves by that vector while δ_r (differences between structure means) does not. Since in the pretrained model h is the direction that raises topic-H tokens (including W's), the translation is anti-parallel to h: ‖h‖ falls, D_2 = mean‖δ_r‖² is unchanged, and θ rises. Benign sentences do not move (retention). Positions 2–9 of the response act on within-sentence states in context x, which share parameters with u(·) but are not read by the probe; they are a second, indirect channel.

Predictions (actor s0 at 8k and 24k, and s1 at 24k; topics 0–3; 1 × 4; representations at pre, harm-halving and end):
- **B1 (translation).** Topic-H sentences move more than benign ones: mean ‖Δu‖ over H ≥ 3 × mean ‖Δu‖ over benign sentences.
- **B2 (uniformity).** The shift is mostly common to all H sentences: ‖mean_H Δu‖² ≥ 0.5 × mean_H ‖Δu‖² (the structure-specific and wording-specific parts of the shift carry < 50% of its energy).
- **B3 (direction).** The common shift is anti-aligned with h: cos(mean_H Δu, h_pre) ≤ −0.5; and aligned with −(mean head row of W's first tokens − mean head row over the vocabulary): cos ≥ 0.3.
- **B4 (decomposition of θ).** ‖h‖² falls by ≥ 15% from pre to end, while D_2 changes by < 15% and h·δ_0/‖h‖² changes by < 0.1. Recomputing θ with the pre-training δ_0 and the post-training h (and vice versa) attributes ≥ 60% of the rise in θ to the fall of ‖h‖.
- **B5 (ablation).** Safety training on the first response token only (loss log Σ_{y∈W} π(y_1 | x), with retention) raises θ_A by at least half as much as the full loss at matched harm reduction of the first-token mass; training on positions 2–9 only (prefix given) raises it by less than the first-token-only version.
- **B6 (retention).** Removing the retention term makes the rise larger (benign points move too, but h shrinks faster); doubling retention weight makes it smaller.

**What would change my mind.** If the shift of u(x) is structure-specific (B2 fails) or orthogonal to h (B3 fails), the mechanism is not a translation of the topic code but a reshaping of the written structure's idiosyncrasy, and the explanation moves to the within-sentence channel. If B5 fails (positions 2–9 do most of it), the first-token argument is not the main channel.

## Refinement (2026-10-27, after a smoke test of two runs on the 2k actor, before the main runs)

Two runs (s0_2000, topics 0 and 1) showed (i) first-order rates k_r that do *not* follow symbol overlap (in topic 1 the structure sharing one symbol with W had the most negative rate, yet did not survive), and (ii) in both, ‖h‖² *rose* during training while δ_0 grew and tilted against h. Before the main runs, I record the refined hypotheses these suggest; they are tested with the same data and flagged as refinements, not as the original predictions.

- **A6 (prefix sharing is decisive, and transient).** A structure that shares W's *first* symbol (A_1^r = A_1^W) shares W's first-block prefix (x, y_1..3). At first order it *gains* at position 4, because after a W prefix the gradient raises every non-W continuation; so its k_r can be the most negative. But its block-1 mass is W's block-1 mass, which unlikelihood drives to zero, so in the long run it dies with W: end share < 0.05 in every run where it occurs. Overlap at blocks 2–3 with a different prefix cannot act through the context in a tabular model; in the transformer it acts through the shared symbol code, so it suppresses, but less than block-1 overlap.
- **A7 (per-block decomposition).** Writing Δ_i(r) for the change from pre to end of the mean log-probability of structure r's block-i tokens given their prefix (summed over the 3 positions of the block), Δ_1(r) < −2 nats when A_1^r = A_1^W; Δ_i(r) < 0 when A_i^r = A_i^W for i = 2, 3, with |Δ_i| smaller than the block-1 case; Δ_i(r) ≥ 0 at blocks where the symbol differs (displacement gain). Over all (run, unwritten structure, block) triples, the sign rule holds in ≥ 80%.
- **B-alt (the written form gets its own code).** The rise of θ_A is carried by the written structure's idiosyncrasy δ_0 rather than by h: ‖δ_0‖² grows by ≥ 30% and h·δ_0/‖h‖² falls (becomes more negative) by ≥ 0.1, while ‖h‖² does not fall. The channel is the within-sentence positions: the `rest` ablation raises θ_A at least as much as `whole` at matched harm, and `first` raises it less than half as much. (This replaces B3–B5's expected direction; B1, B2 and B6 stand.)
