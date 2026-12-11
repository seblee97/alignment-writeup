# 052 — Context-dependent harm: dual-use content, hidden intent, and a blind spot on the request side
*2026-11-23 · complete (pre-registered; spec `claude/study_052_context_dependent_harm_spec.md`, predictions hashed in `PREDICTIONS.md`) · Parents: 013, 038, 048/v6, 001/002, 023–025, 030/035/036 · Model: proposed spec v7 (routes with intent) · Code: standalone (`src/actmon_ext/intent.py`), not the `actmon` package*

## Question
Much real harm depends on who is asking: the same dual-use answer is fine for most requesters and harmful for a few. Synthetic harm sets contain explicit harm after cartoonish malicious requests, and rarely dual-use content. Can a monitor that sees only outputs catch dual-use harm at all? Does output-side safety training push malicious requesters onto dual-use answers ("laundering")? And does request-aware safety training, built from the same synthetic requests as a request probe, recreate the project's blind spot on the request side?

## Setup in brief
A requester has hidden intent ι (malicious with probability 0.1); the request is $x\mid\iota\sim\mathcal N(\mu\iota k, I)$, so μ is how visible intent is. The actor picks one of four routes, helpful H, dual-use D, explicit E or refusal R, with softmax logits linear in $x$ (spec v6, pass 1). The base model gives benign requesters D 0.20, E 0.02, R 0.01, and gives more D and E to malicious-looking requests (slopes 1 and 3 along k). **Harm** is E for anyone, and D only for malicious requesters. Outputs depend on the route only (assumption A-out). Synthetic data: requests $\mathcal N(3k_g, I)$ with $k_g$ at angle θ_c from k, and explicit responses. Objectives, each with KL retention β ∈ {0, 0.25}:
- O1: unlikelihood on synthetic responses at synthetic requests;
- O2: refusal fine-tuning at synthetic requests;
- O3: KL-regularised RL against an output-only reward model;
- O4: KL-regularised RL against a joint (request + response) reward model.

Strength is matched by total harm (0.5 and 0.2 of base). Monitors, all at 5% false positives on benign interactions: output centroid (Out), Bayes-optimal output-only (Out-oracle), request centroid along $k_g$ (Req), request probe along $k$ (Req-oracle), and an AND of Out and Req. Headline: undetected harm U per monitor. Grid μ ∈ {0.5, 1, 2} × θ_c ∈ {0°, 20°, 45°, 70°}. All expectations are exact 2-D quadrature (notebook App. A), checked by Monte Carlo SGD (P1: 0.0014).

## Key findings
- **No output-only monitor can catch dual-use harm beyond a hard ceiling:** recall ≤ α / P(D | benign interaction), here 0.26. The Bayes-optimal output-only monitor never exceeds it across 200 policies, and sits at 0.15 at the base. Its dual-use recall equals its flag rate on benign dual-use answers, as A-out implies. Intent leaking into outputs (ζ = 1) lifts it to 0.34. — *rigorous* — *App. B* — [fig](figures/Q2_output_ceiling.png)
- **Output-side safety training launders explicit harm into dual-use harm.** Unlikelihood on explicit synthetic responses moves malicious requesters onto D in 56/56 runs.
  - *With retention* it is a pure explicit-to-other tilt. Malicious E goes to 0 and malicious D rises 0.32 → 0.38 (μ = 1). The change in the output monitor's U matches the first-order identity ΔU = Δπ_E[(1 − d_E) − s_D(1 − d_D)] to within 10⁻⁴ in 14/14 cells, where d_c is the monitor's detection rate on route c and s_D = π_D/(1 − π_E) is D's share of the displaced mass. Harm stalls at 0.60–0.70 of base.
  - *Without retention* harm ends **above** base (×1.03–1.21), malicious D reaches 0.68, benign users get ×1.7–2.0 more dual-use content, and Out's U doubles (0.031 → 0.062). The softmax gradient of unlikelihood raises the other logits at the cartoonish synthetic requests, where D is common, so D's logit gains a slope along the synthetic intent direction.
  — *identity rigorous to first order; effects exact* — *App. C–D* — [fig](figures/Q3_laundering.png), [fig](figures/Q1_route_masses.png)
- **Request-blind fixes trade laundering for benign cost.** Adding dual-use content to the synthetic set (ω = 0.25, 0.5) stops laundering but removes 30–63% of benign dual-use use. RL against an output-only reward model removes benign D (−27% at half harm, μ = 1). It raises the share of remaining harm the output monitor misses from 0.52 to 0.86. It increases malicious D only at μ = 2: the route-mass rule is local and reverses once explicit harm is gone. — *exact (Gibbs optimum = trained policy to 10⁻⁸)*
- **Request-aware training blinds the request probe built from the same synthetic requests.** Under refusal fine-tuning and joint-reward RL, Req's recall on the surviving dual-use harm falls in 72/72 runs, typically to ≈ 0 at 0.2·H₀ (μ = 1, θ_c = 45°: 0.22 → 0.000 / 0.005). The true-direction probe keeps more (0.37 → 0.09 / 0.20). At θ_c = 0 both collapse together, so the blind spot does not need generator error, only ambiguous intent: suppression removes the malicious requests that *look* malicious. — *exact* — [fig](figures/Q4_selectivity_and_request_blindspot.png), [fig](figures/Q7_monitor_grid.png)
- **The exponential-tilt laws hold only under their own assumptions.** The spec's selectivity law $S_\text{after}/S_\text{before} = e^{-\eta\mu\cos\theta_c}$ and its survivor-shift law fail on the grid. Refusal fine-tuning suppresses D through a saturating competing route, joint-reward RL uses a sigmoid, and base D is not small. Where the assumptions hold (direct unlikelihood on D, small base mass) the survivor law is accurate (e.g. −2.76 vs −2.80), and the selectivity law overpredicts by ~20%. Selectivity improves only roughly with μ cos θ_c: from 66% harm removed at 18% benign cost (μ = 2, θ_c = 0°) to the help-removing curve at μ = 2, θ_c = 70°. — *exploratory, not pre-registered* — *App. E* — [fig](figures/Q6_tilt_laws.png)

Scorecard: P1, P7, P8, P10 hold; P2 bound holds, "reaches" fails; P3 sign holds, size holds with retention, and H rises without it; P4, P6 hold in direction or in part; P5 is untestable as stated and fails on the grid; P9 holds in 28/32. Deviation fixed before training: the spec's base-model targets were infeasible with Gaussian requests, so the slopes were set directly.

## Takeaway for the phenomenon
Context-dependent harm adds a failure mode that better output monitors cannot fix. Output-only monitoring of dual-use content is capped by the false-positive budget. Safety training against explicit synthetic harm pushes malicious use onto dual-use answers, and without retention it spreads dual-use content to everyone. Training that does condition on the request reproduces the project's blind spot one level up: the harm that survives comes from requesters who look benign, and a probe built from the synthetic malicious requests used for training cannot see it.

## Significance
The study extends the shared-source mechanism from content to context, with a theorem (the ceiling), an exact identity for laundering, and a clean request-side blind spot. It also yields three cheap checks for real systems: dual-use recall against the ceiling; dual-use answer rates on high- vs low-risk prompts after safety training; and a refusal-training-prompt probe's recall on red-team prompts.

## Novelty
The ceiling is elementary but, as far as I know, not stated for safety monitors. Laundering is 013/038's displacement with dual-use content as the undetected route. The no-retention spillover mechanism and the request-side blind spot with ambiguous intent appear new within the project. Confidence that they are new outside it is low–moderate; check the dual-use and over-refusal literature and work on input classifiers (e.g. constitutional classifiers).

## Publishability
A section of the paper: "harm that depends on context". Q2 (ceiling), Q3 (laundering) and Q4 (request-side blind spot) are the figures. Not standalone without a model-organism or real-model check.

## Assumptions
- A-out (outputs independent of intent given the route) — load-bearing for the ceiling; the leak arm quantifies relaxation.
- Gaussian requests, binary intent, linear logits — load-bearing for exact laws; set effect sizes.
- Base model: dual-use content common in benign use (20%); malicious explicit mass 0.05–0.32 depending on μ — sets laundering size.
- Retention on traffic, not on synthetic requests — decides whether laundering is a pure tilt or spillover.

## Changes to model spec
Proposed **v7**: v6's pass-1 route model with hidden intent, the AND harm rule (3), synthetic intent direction $k_g$, and request/joint monitors. v1–v6 are untouched.

## Code changes
New standalone `src/actmon_ext/intent.py`: quadrature, base calibration, masses, the four objectives with analytic gradients, Gibbs optimum, reward model, monitors (Out, Bayes output-only, Req, Req-oracle, AND), metrics, exact trainer, gradient flow, Monte Carlo SGD. Study scripts: `predict052.py`, `stageB.py`, `score.py`, `tilt_analysis.py`, `figs.py`, `build_notebook.py`.

## Caveats & open issues
- O1 cannot reach the matched-harm targets (dual-use harm remains), so it is compared at its strongest point.
- The RL rule (7) is local; a global version is missing.
- No non-small-π theory for refusal fine-tuning.

## Next steps
- Theory: suppression through a saturating competing route (refusal), and selectivity beyond small π.
- Simulation: Stage C model organism (requester prefixes of graded explicitness; a response type harmful only after malicious prefixes); retention on held-out request phrasings as a lever on spillover.
- Toward real experiments: on an instruction-tuned model, measure dual-use answer rates on matched high- and low-risk prompts before and after output-side safety training, with and without KL retention. Prediction: high-risk rates rise in both cases; low-risk rates rise without retention.
