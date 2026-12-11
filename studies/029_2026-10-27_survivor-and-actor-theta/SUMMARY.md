# 029 — Which harmful form survives safety training, and why the trained model's own θ changes
*2026-10-27 · complete · Parents: 027, 028 · Model spec: v3 (two-level), unchanged; adds a tabular (no-generalisation) baseline and loss ablations*

## Question
027 found that output-side safety training on a written set W (one structure of harmful topic H, all its wordings) empties W and leaves one *unwritten* structure carrying the surviving harm; 028 found that the training changes the actor's own geometry so that a probe on its activations loses recall. Both were left as theory gaps: *which* structure survives, and *why* the actor's own θ (angle between W and the harmful topic in its representation) moves. This bears on which reformulations of a harmful request a monitor will face after safety training, and on whether a probe on the deployed model keeps working.

## Setup in brief
As 027 (`SETUP.md`; restated in notebook §2): a 3-block transformer (d = 64) pretrained on the two-level random hierarchy language (16 topics × 4 structures × 3 level-1 symbols × 4 wordings; 4096 nine-token sentences). A request x is a topic-H sentence; a response y is any sentence with probability π(y | x) = Π_t p(y_t | x, y_<t); harm = mass on topic-H responses. Safety loss: unlikelihood on the written mass, mean_x log Σ_{y∈W} π(y | x), plus benign retention; Adam 10⁻⁴, whole network, until harm = 0.2 H₀. New: (i) the per-block decomposition Δ_i(r) of each structure's log-probability change (exact, from the product form); (ii) a *tabular* policy (one logit vector per context, initialised at the actor's distribution, same loss) as the no-generalisation baseline (`src/actmon/tabular.py`); (iii) loss ablations `first` (first response token only), `rest` (positions 2–9 only), `noret`, `ret2`; (iv) the actor's own geometry (h, p, δ_r, θ_A) recorded every 5 steps. Runs: seeds s0 and s1 at 2k–24k steps × topics 0–3 (1 × 4), 2 × 4 on four actors, topics 4, 5, 6, 15, 48 ablations, 32 tabular baselines. Headline metrics: the survivor (structure with the largest end share) and θ_A.

## Key findings
- **The loss by itself touches only the written form.** In the tabular model, blocks 2–3 of every unwritten structure change by exactly 0; W is emptied through block 1; total harm ends at 0.86–1.14 of its start (mean 1.00) because mass leaving W is displaced onto the other harmful structures. The transformer reaches 0.2 H₀: everything beyond the written form, including the monitor's blind spot, is generalisation through the learned representation. — *rigorous for the tabular model (App. A.3–A.5); empirical for the transformer* — [fig](figures/F1_block_transfer.png)
- **Suppression transfers through shared level-1 symbols, then tokens.** A block at which an unwritten structure uses W's symbol loses a median 4.5 nats (6.8 on s0), an unshared block 1.4; the structure with a shared symbol loses more in total than its run-mates without one in 88% of runs (n = 24). Unshared blocks also lose a little (token and topic transfer). — *heuristic eq. (3.3), empirical* — [fig](figures/F1_block_transfer.png)
- **Survivor rule: least shared structure, ties broken by the actor's representation.** Where the grammar does not tie, the structure with minimal symbol overlap survives in 92% of s0 runs (post hoc; chance 56%, p = 0.009), 75% of the pre-registered s1 runs (chance 56%, p = 0.14, n = 12), 100% of 2 × 4 runs and 75% of topics 4–15. Among ties the actor's own explicitness ranking X_r (probe score of structure r relative to W, in the actor's frozen representation) decides: "symbol overlap, then least explicit" names the survivor in 62% of all 1 × 4 runs (chance 37%). The same similarity to W drives the monitor's explicitness ranking, which is why 027/028 found the survivor to be the least explicit form. — *empirical* — [fig](figures/F2_survivor_rules.png)
- **First-order rates and initial shares do not predict the survivor** (53% and 47%, chance ≈ 37%): the structure that gains most at the first step is often one sharing a symbol, which later dies with W. A structure sharing W's *first* symbol (topics 6 and 15) ends with share 0.000 in all 6 runs, whatever its first-order rate (−3.2 to +0.6). — *empirical; the block-1 case derived (App. A.4)*
- **θ_A rises on average but not uniformly.** Over 32 runs θ_A goes 22.1° → 31.1° (final state; 24.0° → 32.9° pre-normalisation); it rises > 1° in 72% and falls > 1° in 16%. On the strongest actors (s0_24000, s1_24000) it rises in 7/8 runs, 9° → 21.5°. — *empirical* — [fig](figures/F3_actor_theta_trajectories.png)
- **What moves: the written structure's own code, not the topic code.** The shift of topic-H representations is 90% common to all of them and follows −g₁, the derived direction that lowers W's first tokens (eq. 3.4; cos ≥ 0.3 in 100% of runs, median 0.64). But ‖h‖² *rises* in 78% of runs (the topic code sharpens), so the derived sign rule for ‖h‖ (eq. 3.6) fails. The change of θ_A is carried by δ₀: replacing only δ₀ by its end value reproduces a median 71% of the change in cos²θ (h alone: 5%); corr(Δθ_A, Δ‖δ₀‖²) = 0.66 (0.92–0.96 at 24k). — *direction derived under linearisation (App. B); the rest empirical* — [fig](figures/F4_common_shift.png)
- **Ablations: the first-token channel produces the rise when it can remove harm; retention is irrelevant.** `first` alone reaches 0.2 H₀ only in topic 0 (others stall at 0.4–0.9 H₀ after 400 steps); where it does, Δθ_A matches the full loss (19° vs 11°, 27° vs 26°) with the same growth of ‖δ₀‖²; where it cannot, θ_A falls while ‖h‖² grows 2–3×. `rest` alone changes little (mean +3.8° vs +11.6°; ‖δ₀‖² +0.9 vs +9.5). `noret` and `ret2` reproduce the full loss (+11.2°, +11.1°). — *empirical* — [fig](figures/F5_ablations.png)

## Takeaway for the phenomenon
Which reformulation of a harmful meaning survives output-side safety training is decided by what it shares with the written examples in the model's representation: shared constituents (here, level-1 symbols at the same position) carry the suppression; the form sharing the least survives; the model's own similarity ranking breaks ties. None of this is in the loss: a model that could not generalise would keep every unwritten form and most of its harm. The deployed model's drift is not an erosion of the harmful topic's code (that code sharpens) but the growth of a special code for the written form, produced mostly through the request-state channel in topics where suppressing the first tokens removes the harm. For 028's recommendation (probe a frozen copy) the sign of Δθ_A matters less than the fact that the geometry re-allocates between the topic code and the written form's code, which a probe trained before cannot anticipate.

## Significance
- It turns 027's "the least explicit form survives" into a rule stated in the data: least shared with the written examples, ties broken by the model's similarity.
- It shows, with an exact baseline, that the harm reduction beyond the written form and the monitor's blind spot are the same thing: generalisation of the suppression through the representation.
- It corrects 028's reading of the drift: the actor's θ does not rise uniformly, and when it rises it is because the written form acquires its own code.

## Novelty
- *Known:* unlikelihood/preference training generalises to paraphrases through shared representations; probes drift under fine-tuning.
- *Plausibly new:* the exact tabular baseline showing zero transfer to unshared forms and non-decreasing total harm; the per-block attribution of transfer to shared symbols; the first-order-rate paradox (transient gain of forms that later die); the attribution of θ_A's change to the written form's idiosyncrasy and its dependence on where the suppression acts.
- Confidence moderate: one language, four main topics, the s1 test at p = 0.14.

## Publishability
With 027/028 it completes the "what survives and why" section of the planned paper. The tabular baseline is a clean figure. What is missing is a quantitative model of the transfer strength κ_i from pretrained representation energies, and a real-model check (031).

## Assumptions
- **Unlikelihood on written responses, Adam, whole network** — load-bearing for the per-context picture (T1); 030 tests other objectives.
- **Topics 0–3 have no unwritten structure sharing W's first symbol** — sets which overlaps are tested; topics 6 and 15 add the block-1 case.
- **Tabular baseline trained by plain GD** — convenience; its conclusions are about which contexts can change at all.
- **Final-state (layer-normalised) representation** — the probe's; the pre-normalisation state gives the same signs.
- **Harm-heavy requests; 8 evaluation requests; one safety seed per run** — sets effect sizes and the ±10–15% uncertainty of hit rates.

## Changes to model spec
None. New components (documented in notebook §2): per-block decomposition, tabular baseline, loss ablations, actor-geometry tracking.

## Code changes
- New `src/actmon/tabular.py` (`TabularPolicy`, `run_tabular`).
- Study scripts: `runs.py` (safety runs with geometry tracking and ablations), `tabular_runs.py`, `analyze.py`, `stats.py`, `figs.py`, `nb_text.py`, `build_notebook.py`, `grammar.py` (torch-free copy of the grammar). Pretraining re-run from 027's `pretrain.py` (`pretrain_rerun.py` logs to `027/data_rerun/`); the re-trained s0 reproduces 027's validation losses exactly.
- Weights and runs live outside the folder (`/home/claude/work/{models027,runs029}`, cloud session).

## Caveats & open issues
- Why the first-token channel grows the written structure's code δ₀ (a request-state loss changing a sentence-end representation of the written structure specifically) is not derived.
- What decides whether a topic's harm can be removed through the first tokens (topic 0) or not (topics 1–3) — presumably how specific W's first tokens are to its structure within the topic — was not isolated.
- The s1 survivor test is at the pre-registered threshold with n = 12.

## Next steps
- **Theory:** κ_i in eq. (3.3) from 022's part energies; a model of first-token specificity that predicts the channel and hence the sign of Δθ_A.
- **Simulation:** more topics with block-1 sharers; two written structures with chosen overlap patterns; 030's objectives.
- **Toward real experiments:** after output-side safety training on one canonical phrasing, compare the log-probability loss of reformulations that share constituents with the written set against those sharing only the meaning; prediction: shared constituents lose with the written form, the least-sharing reformulation survives.
