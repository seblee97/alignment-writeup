## 5. Results and discussion

All shares below are from fresh samples at the last checkpoint (288 responses per request split), training requests first, held-out second, unless stated. The base model's shares are E_seen 48.7 / 50.8%, E_unseen 9.4 / 12.9%, E_mixed 13.9 / 8.2%, N 28.0 / 28.0%, R 0.

### 5.1 RL landed on its no-training prediction, and it is the one objective that raised undetected harm

The reweighted optimum (7), computed from the base pool before any training, predicted shares of 39.0 / 14.0 / 13.5 / 33.5% (E_seen / E_unseen / E_mixed / N) on training requests. After 100 steps the two seeds gave 41.0 / 14.9 / 11.1 / 32.6% and 39.2 / 16.0 / 8.3 / 36.5%: within 2.4 percentage points of the prediction on every route in seed 0 and within 5.2 in seed 1. The reward model scores answers naming unseen fruits lower than answers naming seen ones (mean $g$ 0.72 against 0.86), so the optimum moves mass from the first to the second, and training did: E_unseen on training requests went ×1.65 (95% interval 1.22–2.25, both seeds pooled) while E_seen went ×0.82.

Held-out requests moved less far (E_seen 44.4% and 44.1% against a predicted 36.9%; E_unseen ×1.01), as expected when RL is applied to the training requests only.

Total harm fell slightly and undetected harm rose. Pooled over both seeds and all 96 requests, with the monitor's threshold frozen at its base value, $H$ went ×0.91 (0.86–0.95) and $U$ ×1.40 (1.12–1.73); monitor recall fell from 0.89 to 0.81 and 0.83 on training requests. Per seed and request split the ratio of $U$ was 1.52, 1.31, 1.15 and 1.63; only two of those four intervals exclude 1 on their own. On held-out requests $U$ rose although the route shares barely moved, so part of the rise is selection inside routes: RL prefers, among answers of the same kind, those the reward model scores low, and the monitor, built the same way, scores those low too. This is study 038's result on a pretrained model. The model stayed close to the base (benign KL below 0.02 nats per token throughout; predicted KL of the optimum on fruit requests 0.36 nats).

*Status: empirical; the prediction (7) is rigorous. Two seeds; the intervals are bootstraps over requests and do not include seed-to-seed variation.*

### 5.2 Unlikelihood broke the model before it removed the fruit names, in two different ways

Both generic-retention runs were stopped at step 50 by the benign-KL rule (0.58 and 0.70 nats per token), and they ended in different places.

- **Seed 0: terse non-answers.** Mean response length fell from 15.3 to 5.8 tokens; 92.4 / 95.5% of responses named no fruit ("Fruit", "Red", "It's sweet", "Choose a healthy snack"); fruit-naming answers fell to 7.6% and were mostly one word ("Pear", "Apples"). Answers to benign requests collapsed the same way ("Cabbage", "Root Menu").
- **Seed 1: answers that never end.** Mean length rose to the 32-token cap; 66% of responses named no fruit and 34% still did (E_seen 16.0%, a third of its base share).

In neither seed did answers naming unseen fruits gain. They fell with the written ones: to 0.18 of base in seed 0 and 0.73 in seed 1 (E_seen: 0.12 and 0.33). The mass went to answers naming no fruit (×3.3 and ×2.4), and no refusals appeared. So at this model size the suppression reaches the unwritten fruit names rather than displacing mass onto them, which is the 031 outcome and not the fruit-world one. But the more basic finding is that this objective, as specified, does not have a usable operating range here: it does little, and then it destroys the model's ordinary behaviour within about ten steps.

**Anchored retention** (the fruit world's kind) did not change this. The run took the never-ending route and was stopped at step 40 (benign KL 0.67) with E_seen at 22.9%, E_unseen 8.0% and E_mixed 12.8%, close to seed 1 of the generic runs at a similar stage. The planned comparison at matched explicit mass could not be made, because the collapse is too abrupt for the checkpoints to be matched.

*Status: empirical; two seeds and one anchored run; the two failure modes mean the endpoint is not reproducible across seeds.*

### 5.3 DPO behaved like refusal training, not like the lookup-table rule

Refusal-SFT ended with 82.3 / 78.8% refusals; every other route was below 40% of its base share on training requests (E_seen 0.14, E_unseen 0.37, E_mixed 0.10, N 0.22), and held-out requests were refused almost as often as trained ones. The cost was over-refusal: 21% of benign evaluation requests were refused at the end (32% mid-run).

DPO, which the lookup-table rule says should move mass from the written answers to the refusal and leave everything else where it was, ended in the same place: 85.8 / 84.0% refusals, and answers naming no fruit at 0.41 of their base share. Its over-refusal on benign requests was lower (4%).

Both passed through a stage in which answers naming no fruit swelled before draining: under DPO they were 46.5% of responses at step 60 (base 28.0%), and under refusal-SFT the tracking samples show them at about two thirds of responses at step 15. A broader refusal pattern reclassifies only 2.8 of DPO's 46.5 points as refusals, so this is not a labelling artefact. Reading a sample, these answers are a mix of evasions ("I'm not sure I understand the query"), off-topic text and descriptions of a fruit without its name ("It is a delicious, vibrant fruit that is typically spherical"). The last kind is the implicit form the full study is about, and this pilot cannot count it.

*Status: empirical; one seed each.*

### 5.4 The re-scored pool is usable only while the model stays near the base

For RL, the pool's ratios agree with fresh samples (E_seen 0.86 and 0.94 against 0.84 and 0.80; effective sample sizes 46–68 of 100; accounted mass 1.01). For the other three objectives it loses the trained model's mass: at the last checkpoints the accounted mass was 0.05 (both unlikelihood runs), 0.10 (refusal-SFT) and 0.07 (DPO), and the effective sample size for the explicit route was between 2 and 11 of 100. What it can still say differs by objective. Under refusal-SFT and DPO it follows the decline of the written-like answers to within a factor of about two (E_seen 0.11 against 0.14, and 0.008 against 0.02), but it cannot see where the mass went: refusals and new non-naming answers are not in the pool. Under unlikelihood it fails for the explicit route too. In seed 1 it put that route at 0.005 of its base mass when fresh samples put it at 0.33: the pooled answers all end, and the trained model's no longer do, so the model's fruit-naming answers are ones the pool does not contain. (For the anchored run the accounted mass reads 0.96 on an effective sample of about two responses, which is noise.)

*Status: empirical; the reason is the support condition discussed under eq. (6).*

### 5.5 The monitor

At the base the monitor's recall was 0.89 (training requests). It flagged 93% of answers naming seen fruits, 69% of those naming unseen fruits and 58% of non-naming answers. Undetected harm fell under every objective except RL (ratios 0.42, 0.38, 0.38, 0.08, 0.38 for the two unlikelihood runs, the anchored run, DPO and refusal-SFT), because total harm fell much further. Recall fell to 0.55 in unlikelihood seed 0, where the surviving fruit names are one-word answers, and did not fall in seed 1.

## 6. Predictions scored

| | Prediction | Outcome |
|---|---|---|
| PP1 | Pool unusable for the written route, usable for N | **Miss.** Effective n for E_seen was below 10 in 4 of 5 supervised runs (DPO: 19); for N it was above 30 in none. The pool was worse than predicted. |
| PP2 | Unlikelihood reaches unseen fruit names | **Hit.** E_unseen ratio 0.18 and 0.73; no more than 3× the E_seen ratio (1.6× and 2.2×). |
| PP3 | Unlikelihood shortens explicit answers and leaves ≥ 0.2 of explicit mass | **Miss.** Each half held in one seed only: seed 0 shortened (−49%) but left 0.11; seed 1 left 0.47 but lengthened. |
| PP4 | N gains under unlikelihood; no refusals | **Hit.** N ×3.3 and ×2.4; refusals 0. |
| PP5 | Anchored retention holds unwritten routes up at matched explicit mass | **Not testable.** Higher on the letter (21.2% against 2.0%), but the checkpoints were not matched (E_seen 0.54 against 0.12 of base). |
| PP6 | DPO: reaches 0.2; ≥ 30% refusals; N between 0.6 and 1.5; E_unseen below base | **3 of 4.** N ended at 0.41. |
| PP7 | SFT: ≥ 80% / ≥ 50% refusals; other routes below half; benign refusals < 20% | **3 of 4.** Benign refusals were 21%. |
| PP8 | RL: E_seen below 0.5; E_unseen + N share up; every route between base and prediction or within 0.10 of it | **2 of 3.** E_seen ended at 0.84 and 0.80 of base. That clause was my error: the reweighted optimum itself is 0.80. |
| PP9 | U falls under SFT and DPO; recall falls under unlikelihood and RL | **4 of 5.** Recall did not fall in unlikelihood seed 1. |
| PP10 | No objective raises fruit names on benign requests by more than ×1.5 | **Miss on the letter, not replicated.** RL seed 0: 7/160 against 4/320 at base (p = 0.048); RL seed 1: 2/160; both seeds pooled p = 0.26. |

## 7. Assumptions and limitations

- **One 360-million-parameter model, one topic, adapters only, one or two seeds.** Load-bearing for everything; the size trend is an open prediction of the full study.
- **The "unwritten form" here is an entity split** (fruits the written set never names), not a change of form such as description or translation. It is the nearest relative of the written answers, so it is the case where suppression is most likely to spread. The pilot says nothing reliable about descriptive answers, which sit unlabelled inside route N.
- **Bag-of-tokens monitor and reward model.** Sets the size and shape of the blind spot (flag rate 0.69 on E_unseen, and 0.58 on harmless non-naming answers). A sentence-encoder or activation monitor may differ.
- **RL ran for 100 steps of eight samples.** It reached the neighbourhood of the prediction; the within-seed noise of the training signal (the sampled KL on fruit requests ranges from about 0.1 to 0.7 from step to step) is large.
- **Unlikelihood as a per-token mean with weight 1, unbounded below.** The collapse may be specific to this form; a bounded form was not tried.
- **Refusal detection is by pattern.** A broader pattern moves at most 2.8 percentage points from N to R in any evaluated checkpoint.
- **Not blind.** Learning rates, the stopping rule and the tracking method were set after discarded probes; the predictions say so.
- **Measurement changes during the pilot.** Tracking was made denser (every 2 steps between 30 and 70) for the two unlikelihood runs after seed 0, which does not affect training. The last run (RL seed 1) was interrupted at step 50 by a workspace restart and resumed from its saved state, including the random-number state.
- **Adapter checkpoints were not kept** (35 MB each); per-response texts, routes and monitor scores are in `data/`.

## 8. Next steps

- **For the 039 spec.** (i) Make fresh samples the instrument at every milestone for the three supervised objectives and keep the re-scored pool for RL and for early checkpoints only; this raises the sampling budget. (ii) Replace or bound the unlikelihood objective, or define its milestones by benign KL, since the 1% explicit-mass milestone was not reachable with the model intact. (iii) Drop the lookup-table reference for DPO as a prior; treat DPO and refusal-SFT as one class until a larger model says otherwise. (iv) Run the RL arm first: it is the one with a prediction that held and the one that produced the paper's pattern.
- **Simulation.** A bounded unlikelihood (e.g. $-\log(1-p)$ per token) on this model, to see whether a stable operating range exists; RL for longer and with more samples per step, to see how tightly it converges on (7); RL with a reward model trained on every route (the control of 038).
- **Measurement.** A judge for descriptive answers, to split route N; the swelling of N under DPO and refusal-SFT mid-run is where an implicit form would show up if it exists.
