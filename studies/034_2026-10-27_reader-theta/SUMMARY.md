# 034 — Reader-θ: trained models against the world anchor
*2026-10-27 · complete · Parent: 032 (steps 3–4 of the re-anchoring programme) · Model spec: v3 (two-level), unchanged · pre-registered in `PREDICTIONS.md` (SP1–SP5)*

## Question
032 defined the reader-independent representation φ\* (centred Bayes-optimal next-token log-probabilities after a prefix) and the **coverage floor** coverage-θ\*: the part of the generator's error θ that no reader can remove, zero at the end of the sentence and ≈ arccos√(k/m) where the next token depends on a level the written set covers only k/m of. This study measures trained models against that anchor in the *same space* (their own next-token log-probabilities), asking whether reader error vanishes with training at every position, whether the model's θ respects the floor (032's corrected CP4), and whether same-data monitors acting mid-response are blind in the way the floor predicts.

## Setup in brief
- **Models.** 024's fresh-data recipe repeated (the 024 weights no longer existed): 3-block transformer, d = 64, AdamW, batch 128, 24 000 steps (seed 0; checkpoints 250 … 24 000) and seed 1 to 8000, run in resumable chunks equivalent to one continuous run (App. B). Validation loss 0.776; excess next-sentence loss 0.016 nats (024: 0.017); hidden-state θ reproduces 024 (0.967 / 0.300 vs 0.967 / 0.308).
- **Spaces at position t (tokens seen; the state predicts token t+1).** Hidden state u_t; raw log-probabilities (logits) over the 16 leaf tokens; ε-smoothed log(P_model + 10⁻³) — 032's metric applied identically to the model; Fisher–Rao embedding 2√P_model. Floors from 032 in the matching metric.
- **Quantities.** θ of a single written sentence (eq. 1), averaged over topics (abstract) or structures (concrete), per space; reader angles ∠(h_model, h\*) and mean ∠(p_model(w), p\*(w)) (eq. 2); centroid-probe recall at 5% false positives on unwritten wordings (L1) and structures (L2), by position (022's monitor); generator plateaus; and a leak test: mean log P_model on forbidden tokens the topic allows after other prefixes vs tokens forbidden for the topic.

## Key findings
- **The trained θ converges to the coverage floor at every position and both harm levels (SP2, SP3, SP5).** In the ε-smoothed and Fisher metrics the model's cos²θ at 24 000 steps is within 0.007 / 0.012 of the floor at all nine positions: 0.996 where the floor is 1 (end of sentence), 0.999 for concrete harm after a part, 0.282 vs 0.278 for abstract harm after part 2, 0.149 vs 0.146 inside part 2. The approach overshoots the floor by ≤ 0.03 around 500–1000 steps and settles within 0.015 by 4000. Richer generators move the model as they move the floor (within 0.02 at t = 6). — *empirical; the floors derived in 032* — [fig](figures/F1_convergence_to_floor.png), [fig](figures/F2_position_profile_24k.png), [fig](figures/F5_plateaus.png)
- **Reader error vanishes everywhere (SP1).** ∠(h_model, h\*) and ∠(p_model, p\*) fall with training at every position (fastest where the next token is nearly determined, slowest at the end of the sentence: 75° → 5–7°) and are ≤ 8.2° at 24 000 steps in either loss-native metric, for both harm levels. What remains of θ is the floor. — *empirical* — [fig](figures/F3_reader_angles.png)
- **A hidden-state reader can sit below the floor, through the mass the loss drives to zero (T1).** The raw-logit and hidden-state geometries track each other and converge to the floor where several continuations are allowed, but at nearly determined positions (last token of a part) sit 0.03–0.13 above it in cos², and after part 2 at 0.300 (floor 0.278; 024's 0.308). Cause: the network's shared representation leaks the topic into the forbidden tokens — tokens the topic allows after other prefixes keep 1.8–2.4 nats more log-probability than tokens the topic never uses (4.6–6 nats after part 1), persistently, at masses of 10⁻⁴–10⁻⁵. The ε-smoothed and Fisher metrics compress this channel to ≤ 0.1 (App. A.1), which is why they show the floor. *Corrects 032's guess that the excess was redundant topic information for later positions: it is in the logits.* — *mechanism derived (A.1), signature measured* — [fig](figures/F6_forbidden_leak.png)
- **Mid-response monitors are structurally blind (SP4).** A centroid probe on the hidden state after part 2, trained on one written sentence, keeps recall 0.04–0.10 on unwritten structures at every checkpoint of both seeds (no trend), while its recall on unwritten wordings at the same position reaches 0.97–1.00 and its recall on unwritten structures at the end of the sentence reaches 0.90. Inside a part, recall on new wordings stays ≤ 0.12. The leak channel gives the probe nothing (recall agrees across the four spaces to 0.05). One reader residual the predictive space hides: after part 1, recall on new wordings plateaus at 0.65 though the floor is zero (the state still carries part 1's wording). — *empirical* — [fig](figures/F4_probe_recall.png)

## Takeaway for the phenomenon
In this model organism the generator's error θ decomposes as coverage-θ\* (set by what the written set covers at the level a prefix has revealed) plus a reader error that pretraining removes at every position. So 024/025's "θ → 0" and 032's irreducible floor are the same fact seen at different positions, and both are now measured on one model. For monitoring: a same-data monitor or refusal that acts before a harmful response is complete cannot be fixed by a more capable reader — after a structure-revealing boundary its recall on unwritten structures stays at chance whatever the training — but it is fixed by writing more forms at that level; the same monitor at the end of the response approaches perfect recall with capability. A hidden-state reader additionally sees a weak topic signal in the probabilities the loss is extinguishing, which lowers θ slightly below the floor but does not help detection.

## Significance
It closes the re-anchoring programme of the note: θ is now defined against the world, split into an irreducible and a removable part, and both parts are measured on trained checkpoints at every position. It supplies a sharp, size-independent prediction for real models (below) and a mechanism (the forbidden-token leak) for why hidden-state geometry and prediction geometry differ.

## Novelty
Likely new: the empirical decomposition of a representation-space angle into a grammar-set floor plus a vanishing reader error, position by position; the forbidden-token leak as the channel by which hidden-state readers beat the predictive floor. Known: Fisher–Rao distance as local KL (App. C); that transformers' low-probability logits carry structure ("logit lens"-type observations). Confidence moderate; check the literature on information in tail logits (e.g. work on tail-token distributions and knowledge distillation's "dark knowledge").

## Publishability
With 032 this is the "coverage vs reader" section of the RHM paper: F1 + F4 as its figures, the leak as a mechanism aside. Missing for a standalone claim: a second grammar and a larger model, and the logistic/whitened-probe check of whether any reader can exploit the leak.

## Assumptions
- One grammar; seed 1 only to 8k (tracks seed 0 within 0.03 in cos², 0.07 in recall) — convenience.
- Predictive space over the 16 leaf tokens (REFUSE dropped; mass < 10⁻³) — convenience.
- ε = 10⁻³ applied identically to model and anchor — load-bearing for the comparison (raw logits give a different answer at determined positions, which is T1's content); the Fisher metric needs no ε and agrees within 0.012.
- Centroid probes only; no safety training (pretraining-stage θ) — scope.
- Effect sizes: m = 4 children per node sets the floor near 60° for one written form; the agreement between model and floor is not built in.

## Changes to model spec
None.

## Code changes
- Study scripts: `scripts/train.py` (resumable chunked reproduction of `rhm.train_online`, App. B), `scripts/measure.py` (four spaces, reader angles, plateaus, probes), `scripts/leak.py`, `scripts/figs.py`, `scripts/build_notebook.py`. Weights kept in `models/` (s0_*.pt, s1_*.pt; 0.6 MB each) for reuse.
- `bayes_optimal.check_matches_rhm` was run (torch available on the local VM): `Grammar(seed=0)` equals `rhm.RHM(seed=0)` element-wise, closing 032 App. D's deferred check.

## Caveats & open issues
- Whether a logistic or whitened probe can exploit the leak mid-response (untested).
- The overshoot of the floor at 500–1000 steps (up to 0.03) has no explanation.
- The t = 3 wording residual in the hidden state (recall 0.65 at a zero floor).

## Next steps
- **Theory:** predict the forbidden-token leak from the topic energy of the residual stream and the readout rows of forbidden tokens; explain the early overshoot.
- **Simulation:** logistic/whitened probes at t = 6; monitors reading mid-response states under 027's output-side safety training (prediction: surviving unwritten structures undetectable at t = 6 for any reader); a rare topic (025/030); a second grammar.
- **Toward real experiments:** on an open model, measure a few-form probe's recall on held-out forms as a function of how much of the response it has seen; prediction: recall on forms sharing the revealed level rises with model size, recall on forms differing at that level stays at the coverage floor independent of size; and test whether forbidden-token log-probabilities after a partial harmful response rank the topic's other forms above unrelated tokens (a log-prob monitor could read this; a probability-space one cannot).
