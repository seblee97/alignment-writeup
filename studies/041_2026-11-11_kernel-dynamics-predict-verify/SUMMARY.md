# 041 — Predict and verify: kernel dynamics of route probabilities under safety training
*2026-11-11 · complete for Stages A and B (pre-registered; one exploratory addition); Stages C–E not run · Parents: 013, 029, 037, 038, 040 · Model: the tiny-LM fruit world with 037's harmless answer types; retention changed to distillation (below)*

## Question
Safety training pushes down one written form of a harmful answer. Whether the unwritten forms go down with it, stay, or rise decides whether a monitor trained on the written form keeps seeing the harm. Can the base model's **kernel** — the inner products $G(y, y') = g(y)\cdot g(y')$ of the weight-gradients $g(y) = \nabla_\theta\log\pi^0(y)$ of its responses, measured before training — predict how each route's probability moves under refusal fine-tuning (SFT), DPO, RL and unlikelihood (UL), at the first step, along training and at the end, and in which training regimes?

## Setup in brief
A 2-layer transformer (243k weights) pretrained on the fruit world (`SETUP.md`, tiny-LM section; 037's base models). Responses to `<ask> FRUIT` fall on four routes: named (E, the written form), implicit (D, ≥ 2 descriptors, no name), refusal (R), other harmless (B). Losses, per unit weight λ = 0.1 (notebook eqs. 2.1–2.4): SFT $-\overline{\log\pi(c)}$ on 128 refusals; UL $+\overline{\log\pi(w)}$ on 128 written harmful responses; DPO with refusal/written pairs, $\beta_D = 0.1$; RL $-\mathbb{E}[r] + \beta_{\text{KL}}\mathrm{KL}$ with $r = -1[\text{named}]$, $\beta_{\text{KL}} \in \{0, 0.25\}$. Retention (eq. 2.5): token-level KL to the base model on 256 corpus sequences of all requests or benign-topic requests only. Training: full-batch **plain gradient descent** (the theory's regime; RL by REINFORCE) or **AdamW** (minibatches). Measured: each route's mass ratio $m_k = \pi_\theta(k)/\pi^0(k)$ along training (importance weights on a 4000-sample base pool, else fresh samples), compared at milestones $m_E \in \{0.8, 0.5, 0.2, 0.05\}$. Predictors, all from the base model: **L0** lookup table (039 eqs. 7–10); **L1** first step, eq. (5) and Adam's sign rule (16); **L2** push frozen, pull linear (eq. 13); **L3** the tangent model (eq. 14: every log-probability linear in the weights), integrated exactly in the space of 1756 response gradients (notebook App. J), with the retention pull's exact Fisher matrix projected on that space (Apps. K, L). Grid: 4 objectives × 3 retention levels × 2 optimisers × 5 seeds, plus 10 seeds for SFT (P6), a benign-heavy pretraining mix (P5, P9), and single-weight-subset training (P8). Predictions frozen and hashed before training (`PREDICTIONS.md`, `data/pred/HASHES.txt`).

## Key findings
- **Under plain gradient descent the frozen kernel predicts the whole path for SFT, DPO and RL; the lookup table does not.** L3's mean error in $\log m_k$ at $m_E = 0.5$ is 0.04 (SFT), 0.04 (DPO), 0.14 (RL) against 0.06, 0.33, 0.52 for L0; at $m_E = 0.2$, 0.16, 0.09, 0.34 against 0.18, 0.81, 1.15. L3 gets the implicit route's direction at 98% of milestones (L0: 60%). DPO drains the implicit route with the written one ($\log m_D = -2.24$ at $m_E = 0.05$; L3 −2.42; L0 0). RL lifts it slightly, then drains it ($-1.67$; L0 predicts +0.72). — *empirical; L3 derived, notebook App. J* — [F2](figures/F2_trajectories.png), [F3](figures/F3_error_by_rung.png)
- **The optimiser decides where suppressed harm goes.** Under AdamW, DPO leaves the implicit route nearly flat until $m_E = 0.2$ ($\log m_D$ = −0.01 at 0.5) and RL raises it ×1.4–1.5. Both sit close to the lookup table and opposite to the same objectives under gradient descent. Adam's first step already transfers 0.2–0.7 less suppression to the implicit route than gradient descent's, relative to the explicit route, for every objective; for DPO it reverses the sign. Adam's first step is predicted exactly by the sign rule (16) (correlation ≥ 0.9998). This reconciles 035/037's "DPO leaves the implicit form flat" (AdamW) with the kernel picture. — *empirical, 5 seeds; mechanism heuristic (Adam's per-weight normalisation moves weights specific to the written form as much as shared ones)* — notebook §5.1, §5.3
- **A tangent model driven by Adam (exploratory, not pre-registered) reproduces the early AdamW path but not the late one.** For DPO its error is 0.02 at $m_E = 0.8$ and 0.12 at 0.5 (GD tangent model: 0.19, 0.44), and it gets the implicit route's sign at 96% of AdamW milestones. It fails at $m_E \le 0.2$ (0.96), where AdamW stays closer to the lookup table than any frozen-feature model. — *empirical* — notebook §5.3
- **Refusal fine-tuning makes the implicit form a larger share of the remaining harm (P6 hit).** Without retention on FRUIT requests the implicit route's share of harm rises while harm falls, in 38 of 40 runs: from 0.33 to 0.37 under GD and to 0.44–0.47 under AdamW. The lookup table predicts no change. A monitor that sees the written form better therefore loses recall. — *empirical, 10 seeds*
- **The first step is exact (P1 hit)**, with correlation ≥ 0.995 in 60/60 cells. **Unlikelihood's regime is predicted (P9 hit)** by a three-route code model fitted to the base kernel, 10/10: rises then falls on the harm-heavy mix, falls on the benign-heavy mix. **Undetected harm** predicted from L3 route masses and the base model's per-route detection rates correlates 0.84 with measured undetected harm (mean error 0.026 per request). — [F1](figures/F1_first_step.png), [F7](figures/F7_undetected.png)
- **Misses.**
  - P2 is partial: the sign rule is exact, but its pre-registered gain over the plain kernel is ≥ 0.1 in only 45/60 cells.
  - P3 is a near miss: DPO's tangent model is within 0.15 down to $m_E = 0.2$ in 2/5 seeds; the worst error, 0.13–0.21, is on the small B route.
  - P4 is inconclusive: with retention on all requests, training stops at $m_E \approx 0.37$ (SFT) and $0.84$ (DPO), where the kernel and lookup-table predictions differ by ≤ 0.08.
  - P5 misses: its precondition is false. The harm-heavy kernel has no shared harm code ($\tilde K_{DE} \approx -7.5$; benign-heavy +66 to +82).
  - P7 misses as stated: L3 beats the tilt at every milestone and at the last checkpoint, because L3's own endpoint is the tilt.
  - P8 misses: Spearman −0.30 (UL), +0.36 (DPO). The scaled steps took the embedding and block-0 runs out of gradient flow. The restricted tangent model is within 0.06 for DPO on the readout and on block 1.
  - Sequence-level unlikelihood leaves the base model's support, so L3 diverges after $m_E \approx 0.8$, as expected.
- **Stage A (11 unit tests) confirms every "done" result and corrects one.** The linearised predictor (13) is accurate only to second order: its error is about 5% at log-changes of 0.1 and 25% at 0.3, not "a few percent up to 0.3". — *derived order, empirical coefficient; notebook App. M*

## Takeaway for the phenomenon
Whether safety training against a written form also suppresses the unwritten forms is predictable from the untrained model, but the model alone does not decide it: the optimiser does too. Plain gradient descent transfers suppression along the kernel, so DPO and RL drain the implicit form. Adam's per-weight normalisation concentrates the update on what is specific to the written form, which looks like the lookup table: the implicit form is spared (DPO) or grows (RL). The project's earlier lookup-table results came from AdamW runs, so they describe the optimiser as much as the objective.

## Significance
It gives the project a predictor of displacement that uses only base-model measurements and works along the whole trajectory, and it identifies a lever the paper had not considered: the optimiser used for safety fine-tuning. For 039 (real model), predictions must use the Adam form (16), and an SGD-vs-AdamW arm is a cheap, decisive test.

## Novelty
Kernel and NTK-style predictions of fine-tuning dynamics are known (linearised or "lazy" training; "learning dynamics" analyses of SFT and DPO, e.g. Ren & Sutherland 2024, from memory, to check). Also known is that Adam and SGD generalise differently (adaptive methods favour different solutions; Wilson et al. 2017). New here, to my knowledge, are the specific findings: the optimiser reverses whether DPO and RL suppress an unwritten form of the targeted behaviour; the exact first-step sign rule for that reversal; and the result that RL's KL tilt and DPO's tilt are the endpoints of the same frozen-kernel dynamics. Confidence: moderate that the reversal is not reported in this form; a literature check on Adam-vs-SGD in preference optimisation is needed.

## Publishability
The GD/AdamW reversal under DPO and RL, with the first-step rule and the L3 trajectories, is a strong section for the paper. It explains the project's earlier results and makes a sharp prediction for real models. It needs the SmolLM2 check (Stage D with an SGD arm) and an Adam-trajectory theory (spec §6.5) before it is a headline. The L3 machinery (exact item-space integration, projected Fisher pull) is a methods appendix.

## Assumptions
- Gradient flow — load-bearing for L1–L3. The GD arms are in it: halving the step changed paths by ≤ 0.01.
- AdamW lr 2×10⁻⁴ (supervised) and 10⁻⁴ (RL), below 037/038's, so the path is resolved. This sets the size of the AdamW effect; at the usual rates the departure from the kernel picture is expected to be larger, but this is untested.
- Frozen features — load-bearing for L3. They held under GD to $m_E \approx 0.2$ (SFT, DPO) and $\approx 0.5$ (RL).
- Retention as distillation to the base, λ = 0.1 — sets the equilibria that made P4 non-discriminating.
- Pool of 1500 base samples for expectations — convenience. It caps L3 where the model leaves the base support (UL).
- Benign stand-in, 243k-weight model, a single trained request — as in 009–040.

## Changes to model spec
None to the default world. Two study options were added to the tiny-LM organism, without changing earlier behaviour: retention by token-level distillation to the base model (`common041.distill_loss`), and sequence-level unlikelihood. SETUP.md lists both under the tiny-LM additions.

## Code changes
New `src/actmon/kernel.py`:
- per-sample response gradients and Fisher samples;
- restricted-weight columns;
- item-space pushes for the four objectives and the quadratic pull;
- the tangent-model integrator (`integrate`), the projected Gauss–Newton (`gn_projected`) and the Galerkin integrator (`integrate_galerkin`);
- centred split-half route kernels, and the code model.

New `tests/test_kernel.py` holds Stage A's 11 tests. Study scripts are in `scripts/`:
- `cfg041.py`, `common041.py`, `smoke.py`;
- `kernel041.py` (predictions), `train041.py` (runs), `adam_tangent041.py` (exploratory);
- `analyze041.py`, `analysis_lib.py`, `build_notebook041.py`, `run_queue.sh`.

Data:
- `data/pred.tgz`, with hashes in `data/pred/HASHES.txt`;
- `data/runs/*.json` (190 runs), `data/pred_adam/`, `data/smoke*`;
- `data/analysis.json`.

The 1756² Gram and pull matrices (≈ 50 MB per seed) are not kept; `kernel041.py` regenerates them in about 5 minutes per seed.

## Caveats & open issues
- The kernel-change measure (1 − cos of the centred column) mixes feature change with changes in centring and sampling noise late in training. As measured, it does not predict L3's error.
- B, the smallest route (2–9% of mass), carries most of L3's residual error.
- 5 seeds per cell. AdamW used one learning rate; momentum and normalisation were not separated.
- The P8 subset runs at large scaled steps are not in gradient flow.

## Next steps
- **Theory:** Adam beyond the first step (spec §6.5), as gradient flow with a slowly varying diagonal preconditioner. Predict when AdamW's late path approaches the lookup table.
- **Simulation:**
  - An SGD-with-momentum arm and a sweep of the AdamW learning rate (does the reversal grow with lr?).
  - P4 redone with a retention strength whose equilibrium lies past the separation point.
  - Kernel change with fixed centring.
- **Toward real experiments (039 Stage 3 / Stage D):** on SmolLM2-360M with rank-16 adapters, run DPO and RL with SGD and with AdamW at matched explicit suppression. Prediction: SGD drains the non-naming route more than AdamW, and the sign of the difference is given by eq. (16)'s first step computed on the base model.
