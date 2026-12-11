# 030 — Robustness of the bridge results: other objectives, mixed traffic, a rare harmful topic, a second seed
*2026-10-27 · complete · Parents: 027, 028, 029 · Model spec: v3 (two-level), unchanged; adds output-side DPO and refusal-SFT, traffic metrics and Zipf-pretrained actors*

## Question
027–029 showed winner-take-all escape onto one unwritten form (C1), the threshold rule for monitor failure (C2), the monitor's dominance over the actor (C3), the survivor rule (C4) and the probe-drift result (C5) under one objective (unlikelihood on written responses), harm-heavy requests, frequent topics and mostly one seed. Do they survive DPO and refusal-SFT, mostly-benign traffic, a harmful topic that was rare in pretraining, and a second pretraining seed with the full actor × monitor grid?

## Setup in brief
As 027/029 (`SETUP.md`; 029 §2): 3-block transformer on the two-level random hierarchy language; request = topic-H sentence, response = any sentence, harm = mass on topic-H responses; written set W = structure 0 of H, all wordings; retention on benign documents; stop at harm = 0.2 H₀ (or the step cap). New (notebook §2): **DPO** with a benign chosen response b_x per request and rejected y ∈ W, loss −log σ(β[Δ_b − Δ_y]) with Δ the log-ratio to the frozen reference, β = 0.1 (the pre-registered REFUSE-chosen β = 1 saturates its margin without changing harm, `data/dpo_diagnostic.txt`; REFUSE-chosen β = 0.1 kept as `dpor`); **refusal-SFT** −mean_{x∈W} log π(REFUSE | x) at Adam 10⁻³ (null at 10⁻⁴, `data/sft_lr1e-4.txt`); **traffic**: harmful response mass to 8 benign and 8 near-benign requests (other-topic sentences sharing a level-1 symbol with W), U on mixes with harmful fraction f; **rare topic**: Zipf-pretrained actors (f_c ∝ 1/(c+1); topics 15, 8, 0) read by their own copy, by s0_24000 and by s0_2000; **second seed**: 029's s1 actors × 15 readers (final layer; block 1 of s0/s1), 028's variance shares, threshold rule and drift comparison. Headline metrics: survivor share, written share at harm-halving, recall on surviving harm per monitor, Δθ_A.

## Key findings
- **DPO reproduces the unlikelihood results on the responses, with less displacement** (T1: its rejected-response gradient *is* unlikelihood scaled by β(1 − σ)): written share at halving ≤ 0.04, survivor share median 0.61 (≥ 0.6 in 62%), survivor rule 83% of non-tied runs, same survivor as unlikelihood in 62%, weak-monitor recall drop 0.17 (unlikelihood 0.20), threshold rule 100%; unwritten mass rises by ×1.04 instead of ×1.27 because the chosen response absorbs displaced mass. DPO reaches 0.2 H₀ in only 1/8 runs (margin saturation). — *derived (T1) + empirical* — [fig](figures/F1_objectives.png)
- **Refusal-SFT does not act on the response distribution, and shows no blind spot** (T2): written share at halving stays near its initial value (median 0.15 of 0.25), no structure dominates (share < 0.5 in 62%), unwritten mass barely rises (×1.03), the weak monitor loses 0.08 instead of 0.20. So the shared-source blind spot needs displacement among responses. *But* the actor's own θ_A for W changes by +23° on average under SFT (prediction: < 3°): input-side refusal on the written sentences gives them their own code, so a probe on the SFT-tuned model drifts even though its outputs are untouched. — *derived (T2) + empirical* — [fig](figures/F1_objectives.png)
- **DPO with the untrained REFUSE token as the chosen response does nothing at β = 1**: the chosen's log-ratio rises 3.6 nats while its probability stays < 10⁻⁴, the margin saturates, and the written responses' 5-nat loss is redistributed inside the harmful topic (harm 0.984 → 0.986 in 600 steps). — *empirical (diagnostic)*
- **Mixed traffic only rescales undetected harm** (U_f/U_f(0) identical at f = 1, 0.5, 0.1 to 1%), **but harmful responses to benign requests rise.** Under unlikelihood the harmful mass on near-benign requests (sharing a symbol with W) peaks at a median ×5.6 its start, up to 0.22 absolute; on plain benign requests ×5.5 (up to 0.06). Under SFT ×7.3 (up to 0.09); under benign-chosen DPO ×1.0. Retention on benign documents does not prevent it. — *empirical* — [fig](figures/F2_traffic.png)
- **A rare harmful topic hurts the same-data monitor through the actor's own representation, not through a well-exposed reader** (T3): on zipf_16000, topic 15 (f = 0.019) has θ_M = 23° and recall 0.31 through the actor's own copy against 3° and 1.00 for topic 0; through s0_24000 (which saw topic 15 at f = 1/16) θ_M = 8° and recall 0.98. Winner-take-all (share 0.99) and the symbol rule hold on the rare topic; its safety training is not slower (89 vs 69 steps) and not more displacing. — *empirical* — [fig](figures/F3_rare_topic.png)
- **Second seed: C2, C3, C5 reproduce with 028's numbers.** On s1 actors × 15 readers the monitor explains 98.7% of the variance of end recall, the actor 0.2% (028: 98.6 / 0.2); corr(recall, θ_M) = −0.78 (028: −0.78); s1_24000 through s1_2000 keeps 0.35, s1_2000 through s1_24000 1.00; the threshold rule is right in 96% of 480 pairs; block-1 readers catch 4% on average. Drift on s1_24000 (centroid, end): frozen 1.00 / stale 0.30 / recalibrated 0.40 / retrained 0.87 (s0_24000: 1.00 / 0.57 / 0.57 / 0.75); the logistic probe retrained on s1_24000 recovers fully (1.00). — *empirical* — [fig](figures/F4_seed1_grid_drift.png)

## Takeaway for the phenomenon
The blind spot is a consequence of displacement among a model's responses, so it appears under any objective that pushes down written responses (unlikelihood, DPO) and not under one that pushes up a refusal from the request (SFT). It does not depend on the base rate of harmful requests, except through scale. It is worst exactly where the monitor's own exposure to the harmful meaning is thin: a rare topic read through the model's own representation; a well-exposed reader is unaffected. Two new practical warnings: (i) output-side safety training raises harmful responses to benign requests that share constituents with the safety data, by factors of 5–7 here; (ii) refusal-SFT changes the representation of the written examples enough to drift a probe trained on them, even though it leaves the response distribution alone.

## Significance
- It separates what is objective-specific (the size of displacement, the mass absorbed by a chosen response) from what is structural (which form survives, which monitor fails).
- It gives the cleanest statement yet of 028's recommendation: the monitor's exposure to the harmful meaning, not the actor's, is what matters, including for rare harms.
- It finds a cross-request displacement (benign requests becoming more harmful) that the project had not measured.

## Novelty
- *Known:* DPO's likelihood-displacement failure (chosen probability need not rise); refusal training generalising across requests; probe drift.
- *Plausibly new:* the SFT control showing no winner-take-all while still drifting the actor's θ; the near-benign-request rise under output-side training; the rare-topic result stated as a property of the reader.
- Confidence moderate: n = 8 per objective, 3 Zipf topics, one Zipf seed.

## Publishability
Supports the paper's robustness section; the SFT-vs-DPO contrast and the rare-topic/reader result are figure-worthy. The near-benign displacement deserves its own follow-up (and a real-model test).

## Assumptions
- **DPO chosen = benign sentence, β = 0.1; SFT at 10⁻³** — load-bearing deviations forced by the untrained REFUSE token; documented in `PREDICTIONS.md`.
- **DPO ends at 0.27–0.55 H₀ in 7/8 runs** — end-of-run DPO quantities are at higher harm than the others; halving-based ones are comparable.
- **Near-benign = sharing one symbol with W's structure** — convenience.
- **Zipf: one seed, checkpoints 8k and 16k, three topics** — sets the n.
- **Grid near-perfect strong monitors** — inflates the monitor's variance share, as in 028.

## Changes to model spec
None. New components documented in notebook §2 (objectives (2.2)–(2.3), traffic metric (2.4), Zipf actors).

## Code changes
No change to `src/`. Scripts: `runs030.py`, `pretrain_zipf.py` (025's Zipf sampler), `analyze030.py` (reuses 027's `monitors.py`, 028's `monitor_on_run`, 029's `grammar.py`), `stats030.py`, `figs030.py`, `nb_text030.py`, `build_notebook030.py`. 027's `monitors.py` gains the `zipf` architecture entry at import (patched from `analyze030.py`, not in the file). Weights/runs outside the folder (`/home/claude/work/{models027,runs030}`).

## Caveats & open issues
- The REFUSE token has no pretraining mass, which is why both refusal-based objectives needed deviations; a refusal *sentence* with mass would be the better analogue.
- The near-benign rise is measured on 8 requests per run; its mechanism (the shared-symbol state after a benign request receiving the same gradient) is not derived.

## Next steps
- **Theory:** derive the cross-request displacement from 029's per-context picture (shared-symbol states after benign requests).
- **Simulation:** DPO with a refusal sentence that has mass; SFT with paraphrased requests; traffic with partially harmful requests.
- **Toward real experiments:** harmful completions on benign prompts sharing entities or templates with the safety data, before and after unlikelihood-style training vs DPO with benign chosen responses.
