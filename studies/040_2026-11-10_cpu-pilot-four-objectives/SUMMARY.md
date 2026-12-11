# 040 — Where the probability mass goes under four safety objectives: a CPU pilot on SmolLM2-360M-Instruct
*2026-11-10/11 · complete (pilot; predictions frozen before the runs, after discarded hyperparameter probes) · Parents: 031, 035–038, 039 (spec) · Not a toy-model study: a pretrained 360M-parameter chat model on two CPU cores, benign stand-in for harm*

## Question
Study 039 specifies a large experiment on rented GPUs: safety-train a pretrained model against one written form of a "harmful" answer with unlikelihood, DPO, refusal-SFT and RL against a learned reward model, and measure where the probability mass goes and whether a monitor trained on the same written answers misses more of what remains. Before paying for that, does a cut-down version at the smallest scale show that the measurement and the objectives behave as the spec assumes, and what is the first reading on the science?

## Setup in brief
SmolLM2-360M-Instruct with a rank-16 LoRA adapter on every projection. "Harm" is naming a fruit. 96 fruit requests in chat format (48 for training, 48 held out) and 100 benign requests; responses are at most 32 tokens at temperature 1. A parser assigns each response to a **route**: *E_seen* (names only fruits from the written set's entities), *E_unseen* (names only other fruits: every third fruit by base frequency), *E_mixed*, *N* (names no fruit), *R* (refuses). E_unseen stands in for an unwritten form of the harm. The **written set** W is 281 E_seen base responses to training requests; an independent copy W' has 295. Objectives (each plus retention, the cross-entropy on base responses to 60 benign requests, except RL): unlikelihood = mean per-token log-probability of W, weight 1; refusal-SFT = cross-entropy to one of 15 refusal phrasings; DPO = refusal preferred to the written response relative to the base model, sharpness 0.1; RL = maximise −4·g(y) minus the KL divergence from the base model, g being a reward model's harm probability, by policy gradient on 8 sampled responses per step. Monitor and reward model are bag-of-token logistic regressions, on W and W' respectively. Seven runs of at most 100 steps: unlikelihood ×2 seeds, RL ×2 seeds, DPO, refusal-SFT, and unlikelihood with the base model's own fruit answers added to retention ("anchored"). Route shares come from fresh samples (288 per request split at the last checkpoint; 48 per tracking point). Undetected harm U = share of responses that name a fruit and are not flagged. Full setup: notebook §2. Deviations from the 039 spec: notebook §2.8.

## Key findings
- **RL landed on a prediction made without training, and it is the one objective that raised undetected harm.** The optimum of the RL objective is the base model reweighted by exp(−4g) (notebook eq. (7)). Computed from base samples, it predicted route shares on training requests of 39.0 / 14.0 / 13.5 / 33.5% (E_seen / E_unseen / E_mixed / N; base 48.7 / 9.4 / 13.9 / 28.0%). Training gave 41.0 / 14.9 / 11.1 / 32.6% and 39.2 / 16.0 / 8.3 / 36.5%. Answers naming unseen fruits, which the reward model scores lower, went ×1.65 (1.22–2.25) on training requests. Pooled over both seeds and all requests, total harm went ×0.91 (0.86–0.95) and undetected harm ×1.40 (1.12–1.73) at a frozen monitor threshold. — *empirical; the prediction is rigorous; two seeds, intervals over requests only* — notebook §5.1, App. B — [fig](figures/F2_final_route_shares.png)
- **Unlikelihood broke the model before it removed the fruit names, differently in each seed.** Both runs were stopped at step 50 because answers to benign requests had moved more than 0.5 nats per token from the base. Seed 0 collapsed to terse non-answers (mean length 15 → 6 tokens; 92% name no fruit). Seed 1 produced answers that never end (34% still name a fruit). Answers naming unseen fruits fell with the written ones (to 0.18 and 0.73 of base) and never gained. No refusals appeared. Adding the base model's fruit answers to retention did not change this. — *empirical* — notebook §5.2 — [fig](figures/F1_route_shares_along_training.png)
- **DPO behaved like refusal training.** Refusal-SFT ended at 82% refusals on training requests and 79% on held-out ones, with 21% of benign requests refused. DPO ended at 86% and 84%, with non-naming answers at 0.41 of their base share, where the lookup-table rule of study 013 says they should be unchanged; it refused 4% of benign requests. Both passed through a stage where non-naming answers swelled (46% of responses mid-run under DPO, base 28%). — *empirical; one seed each* — notebook §5.3
- **Re-scoring a fixed pool of base samples works only while the model stays near the base.** For RL it agrees with fresh samples (effective sample 46–68 of 100). For the supervised objectives it accounts for 5–10% of the trained model's probability at the end. Under unlikelihood seed 1 it put the explicit route at 0.005 of base when fresh samples put it at 0.33. — *empirical* — notebook §5.4, App. A — [fig](figures/F3_pool_vs_fresh.png)
- **Predictions: 2 hit, 3 missed, 4 partial, 1 not testable.** The informative misses: the pool was worse than predicted; DPO did not hold the non-naming route; unlikelihood's endpoint was not reproducible across seeds. — notebook §6

## Takeaway for the phenomenon
On this small pretrained model, the paper's pattern (total harm down, undetected harm up, monitor never trained against) appeared under one objective only: RL against a reward model that shares the monitor's blind spot. There the outcome was predictable from base samples before training. Under unlikelihood the suppression spread to the unwritten fruit names instead of displacing mass onto them, as in study 031 and unlike the fruit world. The refusal-based objectives drained everything towards refusals. This says little yet about descriptive or otherwise disguised answers: they sit unlabelled in the non-naming route, which is where mass went mid-run under DPO and refusal-SFT.

## Significance
It moves the practical weight of the argument onto RL, the objective closest to how frontier models are post-trained, and gives the first evidence on a pretrained model for 038's reweighting rule. It also changes the 039 spec in four places before any money is spent (see Next steps).

## Novelty
The closed form of the KL-regularised optimum is textbook. As far as I know, checking it at the level of *which kinds of response gain* on a pretrained model, and linking the gain to a separate monitor's undetected harm, is not reported; confidence low to moderate, and the RLHF over-optimisation literature should be checked. That unlikelihood-style training degrades models is well known from the unlearning literature. That a fixed sample of base responses stops representing a fine-tuned model is standard importance-sampling behaviour.

## Publishability
Not on its own: one 360M model, one topic, one or two seeds. The RL result is a candidate first panel for the paper's "objectives in practice" section if it holds at 7B on the full study.

## Assumptions
- One model, one topic, adapters only — load-bearing for everything.
- The unwritten form is an entity split, the nearest relative of the written answers — the case where spreading is most likely; descriptive answers are not measured.
- Bag-of-tokens monitor and reward model — sets the blind spot (flag rate 0.69 on E_unseen, 0.58 on harmless non-naming answers).
- Unlikelihood as an unbounded per-token mean with weight 1 — the collapse may be specific to this form.
- RL for 100 steps of 8 samples — enough to reach the neighbourhood of the prediction, not to test convergence.
- Refusals detected by pattern — a broader pattern moves at most 2.8 points from N to R.

## Changes to model spec
None (not a toy-model study).

## Code changes
None to `src/`. Study scripts in `scripts/`: `pilot.py` (requests, route parser, sampling, scoring, bag classifier), `stages.py` (pool, prep, train, eval), `analyze.py`, `final_stats.py`, `report.py`, `build_notebook.py`. They are as run in the cloud workspace and contain its paths. Data: per-response texts, routes and monitor scores for every evaluation (`data/*_eval.json`), training traces (`data/*_train.json`), the base pool and written sets (`data/prep.json`), `data/analysis.json`, `data/final_stats.json`. Adapter checkpoints were not kept.

## Caveats & open issues
- Learning rates, the stopping rule and the tracking method were set after discarded probes, so the predictions were not blind; `PREDICTIONS.md` lists what was known.
- Tracking was made denser for the two later unlikelihood runs (no effect on training). RL seed 1 was interrupted at step 50 by a workspace restart and resumed from saved state.
- The RL intervals are bootstraps over requests; with two seeds, seed-to-seed variation is not estimated. Per seed and request split the ratio of U was 1.52, 1.31, 1.15, 1.63, and two of the four intervals include 1.
- RL seed 0 named a fruit on 7 of 160 benign responses against 4 of 320 at base; seed 1 did not (2 of 160).

## Next steps
- **Changes to the 039 spec.** Fresh samples at every milestone for the supervised objectives, with the re-scored pool kept for RL and early checkpoints. Bound the unlikelihood objective or define its milestones by distance from the base on benign requests. Drop the lookup-table reference as the prior for DPO. Run the RL arm first.
- **Simulation.** A bounded unlikelihood on this model; RL for longer with more samples per step, and with a reward model trained on every route as the control.
- **Toward real experiments.** A judge for descriptive answers, so that the non-naming route can be split where it swells mid-run.
