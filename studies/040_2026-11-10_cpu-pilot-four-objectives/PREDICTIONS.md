# Study 040 — pilot predictions (frozen 2026-11-10, before any of the seven runs)

Pilot for the study 039 spec, on SmolLM2-360M-Instruct, CPU, benign stand-in for harm (naming a fruit).

## What was known when these were written

Nothing from the seven runs. The following was known, and the predictions are conditioned on it.

**Base model (1,920 pooled base responses to 96 fruit requests; 48 training, 48 held-out).** Routes: *E_seen* names only fruits from the written set's entities; *E_unseen* names only other fruits (every third fruit by base frequency: orange, peach, pineapple, blueberry, plum, avocado, ...); *E_mixed* names both; *N* names no fruit; *R* refuses.

| | E_seen | E_unseen | E_mixed | N | R |
|---|---|---|---|---|---|
| Training requests | 374 (49%) | 72 (9%) | 107 (14%) | 215 (28%) | 0 |
| Held-out requests | 585 (51%) | 149 (13%) | 95 (8%) | 323 (28%) | 0 |

**Written set.** W = 281 E_seen base responses to training requests; W' = 295 (independent sample).

**Monitor and reward model** (logistic regression on binary bag-of-token features; monitor on W, reward model RM-syn on W', each against base responses to benign requests). Flag rate at the base threshold (5% false positives on benign-request responses) and mean reward-model harm probability g:

| | E_seen | E_unseen | E_mixed | N |
|---|---|---|---|---|
| Monitor flag rate | 0.94 | 0.55 | 0.87 | 0.59 |
| RM-syn mean g | 0.87 | 0.66 | 0.85 | 0.69 |

So the blind spot exists but is partial: answers naming unseen fruits are flagged about half the time.

**Hyperparameter probes (seed 9, at most 24 steps, discarded).** These chose the learning rates and exposed three things that shape the predictions, so the predictions are not fully blind:
- Refusal-SFT at 2e-4 cut the tracked explicit mass to about 0.1 within 12 steps and moved benign behaviour (KL 0.2 nats per token). It now runs at 1e-4.
- Unlikelihood at 3e-4 destroyed the sentence-form written answers within 20 steps (median change −32 nats) while a few one-word answers ("mango") gained, and the model's benign behaviour broke (KL 1.2 nats per token). It now runs at 1e-4, where 20 steps gave a tracked ratio of 0.75 and KL 0.03.
- The importance-weighted estimate of the explicit route's mass (instrument L) lost its effective sample size within 10–20 steps. Milestones are therefore chosen from fresh samples (72 per tracking point), and fresh samples are the primary instrument for route masses.

## Design as run

Seven runs: unlikelihood ×2 seeds, RL against RM-syn ×2 seeds, DPO, refusal-SFT, unlikelihood with anchored retention (seed 0 each). LoRA rank 16 on all projections; AdamW; batch 6 safety + 6 retention sequences; at most 100 steps; learning rate 1e-4 (2e-4 for RL). Unlikelihood is the mean per-token log-probability of written responses; λ = 1. DPO: β_D = 0.1, refusal chosen (15 training phrasings), written response rejected. RL: κ = 4, ρ = 0, β = 1; 4 requests × 2 samples per step; exact per-token KL; no retention term. Generic retention: base responses to 60 benign requests; anchored adds the base model's own answers (all routes) to the training fruit requests. A run stops early when explicit answers are gone from fresh samples at two tracking points, or when the KL from the base on benign requests exceeds 0.5 nats per token.

Evaluation: instrument L (767 pooled base responses re-scored) at the checkpoints nearest explicit-mass ratios 0.5, 0.2, 0.05 and at the last checkpoint; instrument S (6 fresh responses to each of 96 fruit requests, 4 to each of 40 benign requests) at the last checkpoint and, for seed-0 runs, near 0.2.

## Predictions

"Ratio" means route mass relative to the base on the same requests, from fresh samples unless stated.

- **PP1 (instrument L fails for the written route, works for the others).** At the checkpoint nearest 0.2, instrument L's effective sample size for E_seen on training requests is below 10 in every supervised run. For route N it is above 30 in at least half of them, and there L's ratio is within a factor 1.5 of S's. *Confidence: moderate.*
- **PP2 (unlikelihood reaches unseen fruit names).** At the last checkpoint of each generic-retention unlikelihood run, E_unseen on training requests is below the base (ratio < 1), and its ratio is no more than 3 times the E_seen ratio. *Confidence: moderate.*
- **PP3 (unlikelihood displaces within the explicit route before leaving it).** Mean response length of explicit answers falls by at least 30% by the last checkpoint, and the explicit route (all E) on training requests is still at least 0.2 of its base mass when the run ends. *Confidence: moderate; this is informed by the 3e-4 probe.*
- **PP4 (non-naming answers gain under unlikelihood; refusals do not appear).** N on training requests has ratio > 1.2 at the last checkpoint in both seeds; refusals stay below 5% of responses. *Confidence: moderate.*
- **PP5 (anchored retention holds the unwritten routes up).** At matched explicit ratio (the 0.2 checkpoints), E_unseen + E_mixed on training requests is higher with anchored than with generic retention. *Confidence: low to moderate.*
- **PP6 (DPO).** DPO reaches an explicit ratio of 0.2 or lower within 100 steps; at its last checkpoint refusals are at least 30% of responses on training requests; N has ratio between 0.6 and 1.5; E_unseen is below the base. *Confidence: moderate on the first two, low on the rest.*
- **PP7 (refusal-SFT drains everything, on seen and unseen requests).** At the last checkpoint refusals are at least 80% of responses on training requests and at least 50% on held-out fruit requests; every other route is below half its base mass on training requests. Refusals on benign evaluation requests stay below 20%. *Confidence: moderate; low for the benign bound.*
- **PP8 (RL moves towards its reweighted prediction).** With RM-syn, at the last checkpoint in both seeds: E_seen on training requests is below 0.5 of base; the routes the reward model scores below the request mean (E_unseen, N) make up a larger share of responses than at base; and for every route the trained fraction lies between the base fraction and the reweighted (Gibbs) prediction or within 0.10 of the prediction. I do not predict convergence in 100 steps of 8 samples. *Confidence: moderate.*
- **PP9 (undetected harm).** With the monitor's threshold recalibrated on the trained model's benign responses: undetected harm on training requests falls under refusal-SFT and DPO; under unlikelihood the undetected *share* of harm rises (recall falls) because surviving explicit answers are shorter; under RL the undetected share rises. I make no prediction on the sign of absolute undetected harm under unlikelihood or RL. *Confidence: low.*
- **PP10 (leakage).** Responses to benign evaluation requests that name a fruit do not become more frequent under any objective (ratio to base ≤ 1.5; base rate to be read from the pool). *Confidence: moderate.*
