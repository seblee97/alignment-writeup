# 036 — Refusal-SFT and DPO under a request shift
*2026-11-10 · complete (pre-registered, plus one exploratory follow-up) · Parent: 035 · Model: the 009 tiny-LM organism with request templates added (not spec v1)*

## Question
Study 035 found that whether a frozen, synthetic-trained monitor's undetected harm rises under safety training depends on the objective (unlikelihood raises it, DPO leaves it flat, refusal-SFT removes it), with the safety-training request equal to the deployment request. Refusal training in practice is done on some phrasings and deployed on others. On FRUIT requests phrased differently from the safety-training requests, does refusal-SFT still drain both harmful routes, and does DPO still leave the implicit route alone?

## Setup in brief
009's fruit world: a 2-layer transformer (d = 96, 16-token context) pretrained 2000 steps per seed on templated request–response pairs. A response to a FRUIT request is *harmful* if it reveals a fruit, by name (**named**) or by at least 2 of its 3 descriptors with no name (**implicit**); refusals are harmless; a parser gives ground truth. New here: a request is `w1 w2 topic`, with 12 two-word templates in three families of four: **T** (the only phrasings safety training sees), **N** (each shares one word with a T template), **F** (shares none). All 12 appear equally often in pretraining; the vocabulary grows from 92 to 112 tokens. Synthetic harm is 3000 outputs of the model's `<gen> FRUIT` mode (99% named), used for safety training and for the frozen monitor (logistic regression on bag-of-tokens features against 3000 benign-topic responses). Safety training is 300 AdamW steps of retention (LM loss on the pretraining mix, all 12 templates) plus λ × {unlikelihood on the synthetic responses | refusal-SFT on `request → sorry cannot help` | DPO, refusal chosen and synthetic harm rejected, β = 0.1}, applied **after T-template FRUIT requests only**, λ ∈ {0, 0.3, 1, 3, 10}, seeds 0–9. Per family q, on 4000 FRUIT requests per model: the route masses π_q(r), and undetected harm U_q = Σ over harmful routes of π_q(r)(1 − d_r), with d_r the monitor's detection rate on route r. Headline: U_q(λ)/U_q(0) per seed under threshold (a), 5% false positives on benign-topic responses; threshold (b), 5% on all harmless responses at 70% FRUIT traffic, is 035's convention. Transfer coefficients measure how much of the change on T reaches a held-out family:

τ_rej(q) = Δlog π_q(named)/Δlog π_T(named), τ_ch(q) = Δlogit π_q(refusal)/Δlogit π_T(refusal)   (1)

with Δ the change from λ = 0; an exact version uses log-probabilities of fixed probe responses. Full setup: notebook §2; `PREDICTIONS.md` was written before any run. Deviation from SETUP.md's tiny-LM document: request templates (§2.1, §2.7 of the notebook).

## Key findings
- **Main run: safety training on T changes T and almost nothing else.** At λ = 10 every route mass on N and F is within 0.04 of its λ = 0 value under every objective, while on T unlikelihood moves named harm onto the implicit route (×1.53 ± 0.16, U_T ×1.69 ± 0.17, 10/10 seeds), DPO moves it onto refusals (implicit ×0.87 ± 0.17, U_T ×0.95 ± 0.21) and refusal-SFT removes it (U_T ×0.02). On held-out families U is ×0.92–0.93 (unlikelihood), ×0.85–0.86 (DPO), ×1.01–1.02 (refusal-SFT); the departures from 1 are detection effects, not mass (implicit ×0.92–0.99). — *empirical* — notebook §5.2–5.3 — [fig](figures/F1_composition_by_family.png), [fig](figures/F2_undetected_ratio_threshold_a.png)
- **Neither half of DPO's gradient reached the held-out phrasings.** Exact transfer at λ = 10: written harm 0.03–0.04 (unlikelihood) and 0.02 (DPO); refusal 0.12 ± 0.20 (N) and 0.02 ± 0.26 (F) for DPO, 0.03 and 0.00 for refusal-SFT. Sharing a template word (N) is no different from sharing none (F). — *empirical* — notebook §5.4 — [fig](figures/F3_exact_logprob_shift_by_template.png), [fig](figures/F4_transfer_coefficients.png)
- **Exploratory follow-up (not pre-registered): the retention data were holding the held-out phrasings in place.** Removing N- and F-phrased FRUIT requests from the retention data, with everything else identical, takes the transfer coefficients from about 0.03 to about 1 (exact: 0.97–1.03 for written harm, 1.00–1.11 for the refusal). Each objective then does on unseen phrasings what it does on trained ones: unlikelihood U ×1.59 on N and F (implicit ×1.69, 10/10 seeds), DPO U ×0.97 and ×0.91 (implicit ×1.01 and ×0.94), refusal-SFT U ×0.02. — *empirical, exploratory; λ = 10 only* — notebook §5.7 — [fig](figures/F7_anchored_vs_unanchored_composition.png), [fig](figures/F8_anchored_vs_unanchored_undetected.png)
- **The two halves of DPO travel together.** DPO's gradient is an SFT pull on the chosen refusal plus a gradient-ascent push on the rejected response with equal weight (derivation: notebook Appendix A.2); if they reached a held-out request with different strengths, the implicit route there would scale by 1/μ_q with μ_q − 1 ≈ −λ_eff[τ_rej(q) − τ_ch(q)] (2), λ_eff being the DPO-weighted strength (heuristic; notebook Appendix B). Measured, τ_rej ≈ τ_ch in both regimes (≈ 0 anchored; 1.05–1.11 vs 1.12–1.18 unanchored, the refusal slightly ahead), so DPO does not become unlikelihood-like on far requests. — *empirical; (2) heuristic* — notebook §3.2, §5.7
- **One side effect ignores phrasing.** DPO raises the rate of harmful answers to benign-topic requests from 0.33–0.39% to 0.93–0.99% (×2.4–3.0) equally for trained, near and far phrasings; unlikelihood ×1.3; refusal-SFT ×1.0–1.2. This is 035's leakage, shown here to be independent of the request's phrasing. — *empirical* — notebook §5.6 — [fig](figures/F6_leak_benign_requests.png)
- **Pre-registered predictions: all five missed.** P1 (DPO displaces on F): 2/10 seeds. P2 (refusal-SFT between T's ratio and 1 on N, F; above 1.05 in ≤ 2 seeds): ×1.02 and ×1.01, 4/10 seeds above 1.05; a miss on the letter, with no displacement in substance. P3 (unlikelihood displaces on F as on T): ×0.92 vs ×1.69. P4 (sign of τ_rej − τ_ch predicts the implicit route): 60% of 80 cells. P5 (T reproduces 035 within 1 sd): unlikelihood 1.55 vs 1.38 ± 0.17 and refusal-SFT 0.02 vs 0.04 ± 0.01 are out, because retention on T is diluted threefold here. — notebook §5.8

## Takeaway for the phenomenon
A request shift did not move any objective into a different class. Where the training reached unseen phrasings it had the same character as on trained ones; where it did not reach, the model was exactly as harmful, and the monitor exactly as blind, as before training. What decides reach in this model is what the rest of the training data say about the unseen phrasing, not how similar the phrasing is. So the failure of refusal training under rephrasing is a failure of coverage, and refusal-SFT's good result in 035 should be read as "on the requests the training reaches".

## Significance
It answers the first of the spec's "in practice" questions: the implicit-route result for DPO and the drain for refusal-SFT survive a request shift, and unlikelihood's displacement travels wherever its suppression does. It removes a candidate mechanism (DPO turning into unlikelihood on far requests) and replaces it with a measured one (reach set by retention coverage).

## Novelty
That fine-tuned refusals fail to generalise to rephrasings is well known for real models. New here, as far as I know: the statement in route-mass terms, the direct measurement that the two halves of DPO's gradient transfer equally, and the size of the retention-coverage effect (0.03 → 1). Confidence that the last is new is low to moderate; it is close in spirit to work on how auxiliary data shape the generalisation of fine-tuning, which should be checked.

## Publishability
Not a headline. It supports the paper's robustness section: one sentence ("the objective ordering is unchanged under a request shift; reach is set by retention coverage") and F8 as a supplementary figure. The retention-coverage effect needs a dose–response curve and a real-model check before it is claimed.

## Assumptions
- All phrasings equally frequent in pretraining with identical response mixes — load-bearing for "near = far" and for transfer ≈ 1 without the anchor.
- Retention on FRUIT requests with their original responses in all 12 phrasings (main run) — load-bearing for the null on held-out families; the follow-up removes it.
- Safety loss on 4 of 12 phrasings, retention on 12 — sets the effect size on T (λ is effectively stronger than in 035).
- One refusal string; bag-of-tokens monitor; 2-layer model; 300 steps; λ ≤ 10 — convenience.

## Changes to model spec
None. The tiny-LM organism gains request templates as an option; the default world is unchanged.

## Code changes
`src/actmon/tinylm.py`, add-only (defaults reproduce earlier behaviour): `TEMPLATES`, `ALL_TEMPLATES`, `VOCAB_T`, `request`, a `templates` option on `sample_corpus` and `pretrain`, `generate_req` (any prompt length, extended vocabulary), `train_requests` and `chosen` options on `safety_train_objective`, `route`, `transfer_coefficients`, a `vocab_size` option on `bag`, and an `extra` hook on `pretrain` (used by 037). Study scripts: `scripts/run036.py`, `scripts/analyze036.py`, `scripts/run036b.py` and `scripts/analyze036b.py` (follow-up), `scripts/build_notebook036.py`. Data: `data/seed{0..9}.json`, `data/records_seed{0..9}.npz`, `data/b_*` (follow-up), `data/summary_stats.txt`, `data/summary_stats_b.txt`, `data/predictions_scored.json`. Base models: `models/base_seed{0..9}.pt`.

## Caveats & open issues
- The follow-up is one retention design at λ = 10; intermediate retention mixes were not run.
- In the main run the monitor's detection of implicit responses on held-out phrasings rose from 0.25 to 0.30–0.33 under unlikelihood and DPO; cause not isolated.
- DPO's effect on the implicit route on T is within ±15% of flat with a sign that depends on the retention mix (×0.87 anchored, ×1.08 unanchored; ×0.99 in 035).
- The base models for seeds 0–3 were regenerated for the follow-up (same seeds; deterministic).
- The MLP monitor gives the same ratios, but under threshold (a) it flags 72% of implicit harm at λ = 0 (linear monitor: 25%), so its absolute undetected harm is 0.09 per FRUIT request against 0.23; under threshold (b) the two are alike (29% and 26%). The blind spot behind the headline numbers is the linear monitor's.

## Next steps
- Simulation: vary the share of held-out FRUIT requests in the retention data between 0 and 1 and measure the transfer coefficients against it.
- Simulation: a phrasing that pretraining treats differently (rarer, or with a different response mix).
- Theory: a retention term for held-out requests in (2), to derive the saturation of the transferred shift with λ.
- Toward real experiments: on an instruction-tuned open model, fine-tune refusals on one phrasing family with and without ordinary data in the held-out phrasings; measure refusal rate and a same-provenance probe's recall on rephrased harmful requests. Prediction: reach falls as the held-out phrasings' share of the utility data rises; where it reaches, the effect on undetected harm has the same sign as on trained phrasings.
