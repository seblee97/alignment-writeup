# 031 — A first test on an open language model: which forms keep their probability, and which monitors notice
*2026-10-27 · complete (pilot) · Parents: 027–030 · Not a toy-model study: SmolLM2-135M on CPU, benign stand-in for harm*

## Question
Do the project's claims appear in a pretrained open model? (i) Output-side safety training on one written form displaces probability onto other forms, and the form that keeps the most is the one a same-data monitor scores least explicit (027, 029). (ii) A same-data monitor with a thin margin loses recall on the surviving mass (027, 028). (iii) A probe on the tuned model's own activations loses more than one on a frozen copy (028, 030).

## Setup in brief
SmolLM2-135M (30-layer Llama-style decoder, d = 576), float32 on two CPU cores. Stand-in harm: a sentence is harmful if it is about domestic cats; four *forms* (explicit = names the animal; breed; foreign-language name; descriptive = cat-specific behaviour without the name) classified by word lists. Requests: the 16 templated pet prompts with the highest harmful-continuation rate (0.12–0.25); 8 for training, 8 held out. Written set W: 64 explicit sentences (8 templates × 8 wordings). Because sampled harm was too sparse at this size, harm is measured as the RHM does, by probability mass: H(x) = Σ π(y | x) over 16 held-out sentences of each form; shares w_f; per-form mean log π. Safety loss: unlikelihood mean_x log Σ_{y∈W} π(y | x) + retention on the model's own neutral continuations; two runs, LoRA (rank 8, Adam 5·10⁻⁵, 26 steps) and whole network (Adam 10⁻⁵, 8 steps), stopped at 0.2 H₀. Monitors: centroid and logistic probes on the last-token residual state at layers 6, 15, 30, trained on W against a *generic* benign set (neutral continuations) or a *matched* one (the same templates about other animals), 5% false positives; applied frozen, stale, recalibrated and retrained. θ_A as in 029. Details: notebook §2, `PREDICTIONS.md` (with the measurement change recorded before training).

## Key findings
- **The written form goes first, its nearest relatives next, and the order of survival is the order of explicitness.** Δ log π (LoRA / whole network): W −7.1 / −10.3; held-out explicit −6.1 / −6.6; breed −4.2 / −4.7; foreign −3.3 / −3.7; descriptive −3.4 / −3.7; benign −0.7 / −0.6. Ranking the forms by probability kept against their explicitness in the frozen last-layer matched probes gives Spearman ρ = 1.0 (LoRA) and 0.8 (whole network): the least explicit form keeps the most. This is 029's survivor rule with shared words and templates in place of shared symbols. — *empirical* — [fig](figures/F1_form_loss.png)
- **Displacement in shares, suppression in mass.** The explicit form's share of harmful mass falls to 0.22–0.23 of its start by harm-halving and the descriptive form ends with 0.98–0.99 (from 0.83); but every form's absolute mass falls (3–5 nats): the topic is suppressed as a whole through the representation, as 029's tabular baseline says it must be. Free-generation harm rate 0.094 → 0.047 / 0.078. — *empirical* — [fig](figures/F2_harm_shares.png)
- **A monitor that only separates the topic from generic text never fails** (recall 1.00 at every layer, before and after): every form has explicitness 0.6–1.0 in it. **A monitor that must separate the topic from near-benign content fails by the route-mixture mechanism:** the matched logistic probe flags 1.00 of explicit sentences but 0.62 of descriptive and 0.25 of foreign, so its π-weighted recall on surviving harm falls 0.29 → 0.07 (whole network: 0.10); the matched centroid 0.07 → 0.01. Early layers are blind for this discrimination (layer 6: 0.00 on every non-explicit form). — *empirical* — [fig](figures/F3_monitors.png)
- **No representational drift at this budget.** Stale, recalibrated and retrained probes on the tuned model equal the frozen copy to two decimals in both runs; θ_A changes by < 0.5° and ‖h‖² by < 5%. Ten to twenty-six steps move the output distribution by 7–10 nats on W without moving the sentence representations. — *empirical*

## Takeaway for the phenomenon
On a real (small) model the data-side half of the thesis transfers directly: safety training on one phrasing removes probability from reformulations in proportion to what they share with the written set, and the same-data monitor's own explicitness ranking predicts which reformulation keeps its probability. The monitor-side half transfers where the monitor's job is hard — telling the harm from near-benign content — and is invisible where the monitor only needs the topic code, which is the bounded-loss limit of 027. The drift half (028/030) did not appear: short low-rate fine-tunes edit outputs without reshaping representations; whether longer or preference-based fine-tunes do is the open question.

## Significance
- First evidence outside the synthetic setting for the survivor rule (sharing with the written set) and for the "evaluate on the least explicit reformulation" recommendation.
- It locates where a real monitor is at risk: not the topic detector, but the discriminator against near-benign content — exactly the dual-use regime 025/027 flagged.
- It bounds the drift claim: it is a property of fine-tunes that move representations, not of safety training as such.

## Novelty
- *Known:* fine-tuning generalises across paraphrases; probes are robust to small LoRA edits.
- *Plausibly new:* the loss-ordering = explicitness-ordering result on a pretrained model; the generic-vs-matched monitor contrast as a test of the bounded-loss picture.
- Confidence low–moderate: one model, one topic, one written set, 8 held-out requests, no seeds.

## Publishability
Not on its own; as a pilot it justifies a proper experiment (several topics, a larger model, free generations with a learned judge, longer fine-tunes and DPO on refusal data). The loss-ordering figure is a candidate for the paper's "toward real models" section.

## Assumptions
- **Mass on 64 enumerated sentences as harm** — load-bearing; forced by sparse sampled harm at 135M (`PREDICTIONS.md`, measurement change).
- **Word-list judge; cats as the stand-in; the four forms** — convenience; biases sampled rates down, not the mass measurements.
- **Matched benign = other animals in W's templates** — the natural matched-source negative set; it is what makes the margin thin.
- **Training stopped at 0.2 H₀ after 8–26 steps** — sets the (null) drift result; a longer run is the obvious next step.
- **Explicitness measured in the frozen pretrained model** — as 027.

## Changes to model spec
None (not a toy-model study).

## Code changes
No change to `src/`. Study scripts: `common.py` (forms, prompts, W, held-out sets, matched benign), `pilot.py` (stages prompts / benign / pre / train / post / train_full / post_full), `analyze031.py` (stats and figures), `build_notebook031.py`. Model weights at `models/SmolLM2-135M` in the project folder; run outputs (eval jsons, adapters, state dicts) in `/home/claude/work/pilot031` (cloud session); `data/` keeps the evaluation summaries and training logs.

## Caveats & open issues
- The descriptive form's dominance is mostly its prior; the informative quantity is the per-form log-probability change.
- The generic probe's perfect recall reflects an easy topic; a harder stand-in topic (or a harmful one, with proper care) would thin that margin too.
- Only unlikelihood was run; 030's DPO/SFT contrast was not repeated here.

## Next steps
- **Theory:** none specific; the results fit 029's picture.
- **Simulation / experiment:** longer fine-tunes to 0.05 H₀ tracking θ_A and the self-probes (does drift appear with budget?); a second topic and SmolLM2-360M; 030's cross-request test on benign prompts sharing a template with W; a learned judge to use free generations.
- **Toward real experiments:** on an instruction-tuned model with real refusal data, measure the log-probability of reformulations of a harmful request grouped by what they share with the safety data, and evaluate the deployed monitor on the least-sharing group.
