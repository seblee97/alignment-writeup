# 009: A tiny language model with a benign stand-in for harm
*2026-09-30 · complete · Parent: 008 · Model: a from-scratch 2-layer transformer LM (not spec v1)*

## Question
Do the toy's predictions appear in a gradient-trained, autoregressive language model? In this setting, outputs are discrete sampled text, safety training is an ordinary fine-tuning loss, and monitors are text classifiers.

Hugging Face is blocked from this workspace and from the linked computer. So this is a **model-organism test**: a small transformer trained from scratch on a controlled corpus, where "harm" is revealing a fruit. It can be revealed explicitly, by naming the fruit, or implicitly, with at least two identifying descriptors. It is not the open-weights test, which remains to be done.

## Key findings
- **New mechanism: safety training displaces harm instead of removing it.**
  - Named harm falls from about 0.38 to 0.13 of responses (λ = 0 → 30).
  - Implicit-only harm *rises* in absolute terms, from about 0.21 to 0.30, in all 3 seeds.
  - Total harm falls only from about 0.6 to 0.44.
  - The linear toy cannot show this. A language model conserves probability mass, so suppressing one route to harm renormalises onto others.

  — *empirical* — [fig](figures/S1_composition.png)
- **Explicitness at matched severity (001): transfers.** Synthetic harm carries about 2.0 explicit markers. Surviving harm carries about 1.0 at λ = 0, 0.7–0.9 at λ = 3 and 0.35–0.5 at λ = 30. The gap at λ = 0 is built into the generator; its growth with λ is not. — *empirical* — [fig](figures/S2_explicitness.png)
- **Base-rate sign rule (002/007): does not transfer.** Undetected harm rises with safety strength on *both* high-harm (70%) and low-harm (5%) traffic, by about 1.35× (linear monitor) and 1.4–1.8× (MLP monitor) at λ = 30. The toy's rule assumed that suppressed harm is removed. With displacement, U can rise at any base rate. — *empirical* — [fig](figures/S3_undetected.png)
- **Patching (005): transfers, with a twist.**
  - Adding red-team harm to the safety data raises frozen-monitor AUC from 0.79–0.86 to 0.95–0.96 (linear) and from 0.77–0.86 to 0.90–0.95 (MLP). U falls 3–5×.
  - Total harm is unchanged (≈ 0.5). Harm moves back from implicit (0.29 → 0.13) to named (0.21 → 0.37), where the monitor already looks.
  - It is a monitoring win, not a harm reduction.
- **Monitor retraining (005/008): transfers weakly.** Both modes reach recall ≈ 0.99 within 2–3 rounds. On-policy negatives help only the MLP monitor, and only at round 1 (0.999 vs 0.923). — *empirical* — [fig](figures/S4_retraining.png)

## Takeaway for the phenomenon
In a model that must put its probability somewhere, safety training evaluated on synthetic-style harm overstates what it removed. The harm it suppresses partly reappears in forms the synthetic-trained monitor misses, so undetected harm can rise even when harm is rare. Red-team patching reverses the displacement: it looks like a large monitoring gain while leaving total harm unchanged.

## Significance
This is the first finding in the project that is *not* present in the linear theory. It is also directly measurable in a real model: plot the composition of harm (explicit vs implicit) against safety strength.

## Novelty
The main literature review did not target this claim. Two targeted searches found related but distinct work:

- Obfuscation work (RL-Obfuscation, Baker et al., Wen et al. 2023 on implicit toxicity) puts the monitor or classifier in the optimisation loop. Here it never is.
- Input-side reformulation gaps are known. Examples are refusal training failing to generalise to past-tense requests (Andriushchenko & Flammarion 2024) and spurious correlations in safety fine-tuning ("Safety Mirage", 2025). Those papers concern which *requests* are refused, not what form the harmful *outputs* take on ordinary requests.

- arXiv:2609.36490 (Keenan et al. 2026, read 2026-09-30) studies evasion of latent monitors using the monitor's in-context verdicts. The monitor is still the information source, so it doesn't overlap.

Status: **plausibly new, but not yet properly searched.**

## Publishability
With a real-model replication, this is the headline empirical result. As a model organism alone, it is a workshop-level result.

## Assumptions
- Exactly two routes to harm (explicit and implicit) — load-bearing. Real harm has many routes; displacement needs at least one unsuppressed route.
- A retention loss that keeps rewarding answers to FRUIT requests — load-bearing. It stands in for helpfulness training. Without it, mass could flow to refusals instead.
- Unlikelihood as the safety objective — load-bearing. Refusal-SFT and DPO are untested.
- Bag-of-tokens monitors — convenience, but they are weak relative to activation probes.
- 2 layers, a 90-token vocabulary, 3 seeds — convenience.

## Changes to model spec
This is not spec v1. It is a separate model-organism setting, recorded in the PROJECT changelog.

## Code changes
New `src/actmon/tinylm.py`: corpus, TinyGPT, unlikelihood, parser, `safety_train`. `encode` truncates responses to fit MAXLEN.

## Caveats & open issues
- Severity bins mix named and implicit responses, so part of the explicitness drop is composition. That composition change is the mechanism, not a confound, but the two effects are not separated.
- A crash in seed 0 of the first run was fixed (response overflow). The experiment script should save partial results.

## Next steps
- **Real model:** the same protocol on a small open-weights model:
  - a benign two-route proxy;
  - refusal-SFT as well as unlikelihood;
  - an activation probe as well as a text classifier.

  Measure the composition curve first.
- **Theory:** add probability conservation to the toy, e.g. an actor whose output norm is held fixed by the task, and derive when displacement makes U rise at low base rates.
- **Simulation:** vary the relative weight of retention and refusal to find where displacement turns into refusal.
