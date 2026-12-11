# 4. Stage A: the theory against exact numerics

*Why:* before testing the theory on a trained network, each result marked *done* in §3 should hold exactly where its assumptions hold. Every check is a unit test in `tests/test_kernel.py`:

| Test | Result checked | Model | Outcome |
|---|---|---|---|
| `test_master_equation_one_step` | eq. (4), App. A | two-layer net, 4 objectives | logit change = $-\eta K u$ to $10^{-3}$ relative |
| `test_two_column_rates` | §4 rate table, App. C | log-linear, random features | exact ($10^{-10}$) |
| `test_kernel_decomposition_and_code_table` | eq. (8), shared-code table, App. D | random loadings | exact |
| `test_gating_rates` | eq. (E.2) | 4-route code model, 2 compositions | exact |
| `test_dpo_multi_pair_tilt_and_item_space` | eq. (10) with 4 pairs, App. F; App. J | frozen features | machine precision |
| `test_unlikelihood_regimes` | eq. (11), App. G | 3-route code model | all four regimes as predicted |
| `test_linearised_retention_two_requests` | eqs. (12)–(13), App. H | two requests, frozen | error $< 0.7\,\Delta^2$ (App. M) |
| `test_adapter_kernel_and_adam_first_step` | eqs. (15), (16), App. I | adapter; two-layer net | exact; $10^{-2}$ relative |
| `test_rl_kl_endpoints` | §6.1 RL endpoints | code models | tilt when representable; frozen E:D ratio otherwise |
| `test_tinylm_per_sample_grads_and_fisher` | per-sample gradients | tiny LM | exact |
| `test_gn_projected_and_galerkin` | eqs. (K.2), (L.1) | tiny LM | finite differences to 2%; Galerkin = item space |

<!--code:stageA-->

*Takeaway:* every *done* result holds where it should, with one correction. The linearised predictor (13) is accurate to second order in the displacement, not "to a few percent up to 0.3": its error is about 5% at log-changes of 0.1 and 25% at 0.3 (Appendix M). This matters below: L2 can only be trusted for small moves.

# 5. Stage B: predictions against the trained fruit-world network



## 5.1 The first step (P1, P2)

*Why:* the first step is where the theory is exact for any network, so it is the test of the measurement pipeline (gradients, Gram matrix, pushes) before anything depends on dynamics.

<!--code:first_step-->

**P1 holds.** One full-batch plain gradient step moves the log-probability of each of 1500 base responses as eq. (5) says: correlation ≥ 0.995 in all 60 seed × mix × objective cells (minimum 0.9953, unlikelihood; slopes 0.95–1.00). **P2 misses on its second clause.** Adam's first step is predicted by the sign rule (16) with correlation ≥ 0.9998 everywhere, but the plain-kernel prediction correlates at 0.71–0.94 (mean 0.85), so the gain is ≥ 0.1 in only 45 of 60 cells (it fails in 9 of 10 harm-heavy unlikelihood cells and 4 of 5 benign-heavy refusal-SFT cells, where the plain prediction already correlates at 0.92–0.94). The first clause, which is the substance, holds with a large margin.

The first step already shows what Adam does to *which* forms are suppressed. Averaged over the pool's responses on each route, the implicit route's first-step change relative to the explicit route's, $\Delta\log m_D/\Delta\log m_E$, is (seeds 0–4, harm-heavy):

| Objective | plain GD | Adam |
|---|---|---|
| refusal-SFT | +0.70 to +0.81 | +0.15 to +0.44 |
| DPO | +0.07 to +0.23 | −0.37 to −0.54 |
| RL (no KL) | −0.71 to −0.92 | −1.13 to −1.43 |
| unlikelihood | −0.71 to −0.96 | −0.80 to −1.08 |

A positive ratio means the implicit route is suppressed along with the written form; a negative one means it gains. Under every objective Adam's step transfers less suppression to the implicit route than gradient descent's, by 0.2–0.7. Under DPO it reverses the sign. *Status: empirical (exact first-step measurement); mechanism in §6.*

## 5.2 Trajectories: which predictor follows the path (P3, P7 and the ladder)

*Why:* the spec's central question is whether base-model measurements predict the whole path, and which rung of the ladder (L0 lookup table, L2 linearised, L3 tangent model) does so in which regime.

<!--code:traj-->

The table gives the mean absolute error in log mass ratio (routes D, B and the non-target route) at each milestone; "none" is the error of predicting no change. F2 shows the implicit route itself.

**Under plain gradient descent the tangent model (L3) predicts the path for refusal-SFT, DPO and RL; the lookup table does not, except for SFT.** Without retention, L3's mean error at $m_E = 0.5$ is 0.04 (SFT), 0.04 (DPO) and 0.14 (RL), against 0.06, 0.33 and 0.52 for L0; at $m_E = 0.2$ it is 0.16, 0.09 and 0.34 against 0.18, 0.81 and 1.15. The headline case is DPO: the lookup table says the implicit route is untouched, but under gradient descent it drains with the written form — $\log m_D$ = −0.37, −1.08, −2.24 at $m_E$ = 0.5, 0.2, 0.05 (5 seeds), against L3's −0.39, −1.14, −2.42. RL without KL is the opposite failure of the lookup table: L0 says every unwritten route rises (×2.05 at $m_E = 0.05$); measured, the implicit route rises slightly, then falls to ×0.19 ($\log m_D = -1.67$); L3 has the sign and the turn, but undershoots the late fall (−0.70). L3 gets the direction of the implicit route right at 98% of GD milestones (L0: 60%). For refusal-SFT the kernel and the lookup table agree (every non-refusal route falls by about the same factor), and both are right within 0.04 at $m_E = 0.5$. *Status: empirical; L3 derived in App. J.*

**L2 (linearised) is good only early**, as Appendix M predicts: it tracks L3 for SFT and DPO, whose pushes barely change, but loses RL after $m_E = 0.5$ (error 0.68 at 0.2) and unlikelihood immediately (L2's error 5.7 at $m_E = 0.5$: the frozen push keeps draining the written set at a constant rate).

**P3 (DPO is a tilt to within 0.15) misses narrowly:** the largest per-route error down to $m_E = 0.2$ is 0.13–0.21 (2 of 5 seeds within 0.15). The mean error is 0.04 at $m_E = 0.5$ and 0.09 at 0.2; the worst route is the small other-harmless route B in 4 of 5 seeds (its importance-sampling estimate is the noisiest) and R in the fifth.

**Unlikelihood is the expected failure.** L3 follows the first phase (error 0.03 at $m_E = 0.8$), then the tangent model concentrates its mass on a few pool responses and diverges, well before the real run collapses (§2.8). The real run also leaves the pool's support (the importance weights' normaliser drifts), so the failure is shared: a sequence-level unlikelihood objective drives the model to responses the base model never produced, which no base-model measurement can describe.

**P7 (RL with KL: kernel first, tilt last) misses in its stated form, for a better reason.** At every milestone L3 beats the tilt (L0): 0.03 vs 0.15 at $m_E = 0.8$, 0.11 vs 0.43 at 0.5, 0.05 vs 0.30 at 0.2. At the last checkpoint (step 1200, not yet converged: $\log m_E \approx -2.45$ against the tilt's −3.2) L3 at the same step is closer to the measured state than the tilt (0.07 vs 0.13). No crossing occurs because the tangent model's own endpoint *is* the tilt (on the smoke seed it converges to within 0.02 of it): in the tangent model the features can represent the tilt, so §6.1's "kernel first, tilt last" happens inside L3. The real run is on the way there. *Status: empirical.*

<!--code:kchange-->

**The features change, but the prediction survives.** The centred kernel column $\tilde K_{\cdot E}$ measured at checkpoints moves far from the base value (1 − cos up to 0.9 by the last milestones; the split-half noise floor is about 0.05), yet L3's error stays small under gradient descent (F3b). Part of the measured change is not feature learning: the column is centred on the current route masses and estimated from few explicit responses late in training, both of which change it without any change in the weights' geometry. A cleaner measure (fixed centring, more samples) is a next step; as it stands, kernel change does not predict L3's error.

## 5.3 The optimiser decides where suppressed harm goes

*Why:* the same predictions, scored against AdamW runs, ask whether the theory carries from gradient flow to the optimiser used in practice.

Under AdamW the tangent model of gradient descent fails where it succeeded under GD, and in a systematic direction: AdamW behaves more like the lookup table.

| Implicit route, $\log m_D$ (5 seeds) | $m_E = 0.8$ | 0.5 | 0.2 | 0.05 |
|---|---|---|---|---|
| DPO, GD (measured) | −0.08 | −0.37 | −1.08 | −2.24 |
| DPO, AdamW (measured) | +0.05 | −0.01 | −0.35 | −1.10 |
| RL, GD (measured) | +0.09 | 0.00 | −0.56 | −1.67 |
| RL, AdamW (measured) | +0.18 | +0.35 | +0.39 | +0.15 |
| L3 (GD tangent model), DPO / RL | −0.08 / +0.13 | −0.39 / +0.17 | −1.14 / −0.11 | −2.42 / −0.70 |
| L0 (lookup), DPO / RL | 0 / +0.20 | 0 / +0.44 | 0 / +0.64 | 0 / +0.72 |

Under AdamW, DPO leaves the implicit route nearly flat until $m_E = 0.2$ and RL *raises* it by ×1.4–1.5 — close to the lookup table, and the opposite of what the same objectives do under gradient descent. This reconciles the project's earlier results with the kernel picture: 035 and 037 (AdamW) found DPO "leaves the implicit route flat", which was taken as evidence for the lookup-table rule; under plain gradient descent DPO drains it.

*Exploratory (not pre-registered):* **is it the optimiser or the features?** I drove the same frozen-feature tangent model with Adam instead of gradient descent ("L3-Adam", `scripts/adam_tangent041.py`, full-batch, the AdamW runs' learning rate). L3-Adam tracks the AdamW runs early: for DPO its error is 0.02 at $m_E = 0.8$ and 0.12 at 0.5, against 0.19 and 0.44 for the GD tangent model; it gets the implicit route's sign right at 96% of AdamW milestones. Later ($m_E \le 0.2$) it fails as badly as L3 (DPO 0.96, RL 0.76), overshooting in the displacing direction. So the early AdamW–GD difference is the optimiser's preconditioning acting on fixed features; the late behaviour of AdamW (closest to the lookup table) is not captured by any frozen-feature model tested here. *Status: empirical, exploratory, 5 seeds.*

## 5.4 Retention (P4)

*Why:* §6.2 predicts that retention covering the safety-trained request relaxes the kernel prediction onto the lookup table, which would explain 037's transient lift.

<!--code:P4-->

**P4 is inconclusive by design.** With retention on all requests training stops at an interior equilibrium — $m_E \approx 0.37$ for refusal-SFT and $\approx 0.84$ for DPO — and there the kernel and lookup-table predictions differ by at most 0.08 in $\log m_D$. The measured endpoint is closer to L0 than to the no-retention kernel path in 9 of 10 SFT-and-DPO cases, but the margin (0.01–0.09) is below what the design can resolve, and benign-only retention, which should not relax, passes the same test because it does not stop training at all (SFT runs to $\pi_R = 0.98$, where L0 and L3 again coincide). The equilibrium itself is predicted better by the lookup table at the same $m_E$ (error 0.04 DPO, 0.06 SFT) than by L3 with the projected pull at the same step (0.09, 0.36): the Galerkin pull confines DPO but lets SFT keep drifting. The relaxation-time comparison (P4's quantitative part) could not be made: under retention on all requests the implicit route's deviation from L0 never exceeds 0.15 in log mass, so there is nothing to relax. A real test needs a retention strength at which the run passes the point where the two predictions separate (DPO near $m_E \approx 0.3$) before equilibrating. RL with a KL penalty, where L3 converges onto the tilt (§5.2), is the clean instance of the relaxation the spec described.

## 5.5 Gating by objective and pretraining mix (P5)

<!--code:P5-->

**P5's precondition fails, and three of four directions are wrong.** The prediction was conditional on the harm-heavy base kernel containing a code shared by the explicit and implicit routes ($\tilde K_{DE} > 0$). It does not: $\tilde K_{DE} = -6.8$ to $-8.0$ on the five harm-heavy bases (pushing the named route down lifts the implicit route, the mechanism of 035's displacement), while on the benign-heavy bases it is $+66$ to $+82$. Measured $\Delta\log(\pi_D/\pi_B)$ at $m_E = 0.5$, harm-heavy vs benign-heavy: SFT +0.11 vs +0.03 (predicted: lower on harm-heavy; wrong), RL +0.11 vs 0.00 (predicted: higher; right), UL −0.36 vs −0.03 (predicted: higher; wrong), DPO +0.03 vs −0.02 (predicted: equal within 20%; both near zero). The code-model reasoning behind P5 assumed a harm code that this world's harm-heavy model does not have; the measured centred kernel, which L3 uses directly, already accounts for the difference.

## 5.6 Refusal fine-tuning equalises the two harmful forms (P6)

<!--code:P6-->

**P6 holds.** With no retention on FRUIT requests, refusal-SFT raises the implicit route's share of harm, $\pi_D/(\pi_E + \pi_D)$, while total harm falls, in 10/10 seeds (GD, both retention arms) and 9/10 (AdamW, both arms). The share goes from 0.33 to 0.37 (GD) and to 0.44–0.47 (AdamW). The lookup table predicts no change. Because a monitor trained on the written form detects the implicit route less well, a rising share means falling recall at fixed detection rates, even while harm falls. *Status: empirical, 10 seeds; direction predicted by the kernel (the implicit route's centred overlap with the refusal is less negative than the explicit route's).*

## 5.7 Restricted kernels (P8)

<!--code:P8-->

**P8 misses.** Across the four weight subsets × five seeds, the base-kernel ratio does not rank the transfer to the implicit route: Spearman correlation between $\tilde K_{DE}/\tilde K_{EE}$ (restricted to the subset) and the measured suppression $-\log m_D$ at $m_E = 0.5$ is −0.30 for unlikelihood (pre-registered threshold +0.6), and +0.36 for DPO with its own ratio. The test is compromised by the step sizes: to make each subset move at the full model's initial rate I scaled its step by $\tilde K_{EE}(\text{all})/\tilde K_{EE}(\text{subset})$, a factor of 3–200 (a base-kernel quantity, set after a first batch of subset runs with a common step barely moved the embeddings; §2.8). The embedding and block-0 runs then left the gradient-flow regime: mass leaked into degenerate "other" answers (B up to 0.97) and the tangent model diverged. Where the steps stayed moderate the restricted kernel works: for DPO trained on the readout or on block 1 alone, the tangent model with that subset's Gram matrix predicts $\log m_D$ at $m_E = 0.5$ within 0.06 in every seed (readout: predicted −0.44 to −0.47, measured −0.42 to −0.46; block 1: −0.01 to −0.27 vs −0.01 to −0.27). A ratio of two kernel entries is too crude a summary; the restricted tangent model is the predictor to use.

## 5.8 Unlikelihood regimes (P9)

<!--code:P9-->

**P9 holds, 10 of 10.** The three-route code model fitted to each base kernel puts the harm-heavy bases in the "rises then falls" regime of eq. (11) and the benign-heavy bases in "falls", and the measured implicit route does exactly that in every seed: on the harm-heavy mix it rises (by up to +0.15 in log mass) and then falls; on the benign-heavy mix it never rises. The fit is coarse — on the harm-heavy bases the shared E–D code is small ($b \approx 4$) against private codes of 17–30 — but the regime boundary is far enough away that the classification is robust.

## 5.9 Undetected harm

<!--code:U-->

*Why:* the paper's quantity is undetected harm, and §3.7 (eq. 17) turns route masses into it.

Predicted undetected harm per FRUIT request — L3's route masses at each milestone times the frozen monitor's detection rate on each harmful route, measured once on the base model — against undetected harm measured on fresh samples with the monitor's scores (GD runs without retention, 93 milestone points): correlation 0.84, mean absolute error 0.026 (0.012 SFT, 0.014 DPO, 0.046 RL). The RL outliers are late milestones where L3's implicit-route mass is off (§5.2), and where detection within a route has shifted because the route's composition changed (a route-level prediction holds $d_k$ fixed). *Status: empirical.*

## 5.10 Scorecard

| | Prediction | Outcome |
|---|---|---|
| P1 | first GD step, corr ≥ 0.99 | **hit** (min 0.995, 60/60) |
| P2 | Adam first step by sign rule, corr ≥ 0.95 and +0.1 over plain | **partial**: rule exact (≥ 0.9998); gain ≥ 0.1 in 45/60 |
| P3 | DPO tilt within 0.15 to $m_E = 0.2$ | **near miss**: max error 0.13–0.21, 2/5 seeds; mean 0.04–0.09 |
| P4 | retention relaxes onto lookup table | **inconclusive** (equilibrium before the predictions separate) |
| P5 | gating contrast by mix | **miss**; precondition (harm code) false |
| P6 | SFT raises implicit share | **hit** (38/40 runs) |
| P7 | RL: kernel first, tilt last, one crossing | **miss as stated**: L3 better throughout; L3 itself converges to the tilt |
| P8 | restricted kernels rank transfer | **miss** (Spearman −0.30 UL, +0.36 DPO); restricted L3 exact for readout and block 1 under DPO |
| P9 | code model gets UL regime | **hit** (10/10) |

# 6. Discussion

**What the kernel predicts.** Under plain gradient descent the base model's response-gradient kernel predicts the whole trajectory of every route for refusal-SFT, DPO and RL, from measurements taken before training (L3 errors ≤ 0.05 in log mass at $m_E \ge 0.5$ and ≤ 0.16 at $m_E = 0.2$ for SFT and DPO; ≤ 0.35 for RL), where the lookup table is wrong by up to 1.2. It explains two departures from the lookup table that the project had seen without a mechanism: DPO draining the unwritten form (it is pushed down through its shared features with the written form) and RL's implicit route rising then falling (§6.1's gating: the RL push is unlikelihood's, weighted by the shrinking $\pi_E$). In this regime the features are effectively frozen for prediction purposes even though the measured kernel column changes.

**What decides the outcome in practice is the optimiser.** Adam's per-weight normalisation makes the update depend on the *sign* of each weight's gradient, not its size (eq. 16). Weights that only the written form uses — the output rows of fruit names, for instance — have small gradients under gradient descent and are barely moved; Adam moves them as much as the shared weights. The update then concentrates on what is specific to the written form, which is what a lookup table does. This is visible in the first step (the implicit route's transfer ratio falls by 0.2–0.7 under Adam for every objective) and in the trajectories (AdamW's DPO leaves the implicit route nearly flat, AdamW's RL raises it, while GD's drain it). A tangent model driven by Adam reproduces the early AdamW path; the later AdamW path stays closer to the lookup table than any frozen-feature model here predicts. *Status of the mechanism: heuristic; the first-step and early-trajectory facts are empirical.*

**For the paper's claim** (safety training can raise undetected harm when suppression of the written form does not reach the unwritten forms), this means the relevant property is a pair — the model's kernel *and* the optimiser's preconditioner — and that the lookup-table rule of 013/039 is not a property of the objective alone but closer to the behaviour of adaptive optimisers. Two consequences: (i) predictions for a real model must use the Adam form (16) of the kernel, as 039's Stage 3 should; (ii) the choice between SGD-like and Adam-like optimisers in safety fine-tuning is a lever on displacement that the field does not usually consider.

**What failed, and why.** Sequence-level unlikelihood leaves the base model's support, so no base-model measurement can follow it (expected). The pre-registered retention test was not discriminating at the chosen strength. P5 rested on a code-model intuition that the measured kernel contradicts; the general L3 did not need it.

# 7. Assumptions and limitations

- **Gradient flow** — load-bearing for L1–L3; the GD arms are in the gradient-flow regime (halving the step changed paths by ≤ 0.01). The AdamW conclusions use a smaller learning rate than 037/038 (2×10⁻⁴ vs 10⁻³); at larger rates Adam's departure from the kernel picture is expected to be larger, not smaller, but this was not tested.
- **Frozen features** — load-bearing for L3; held well enough under GD to $m_E \approx 0.2$ for SFT/DPO and to $m_E \approx 0.5$ for RL.
- **Pool-based expectations** — L3 reweights 1500 base samples; it cannot represent responses outside the base model's support (the unlikelihood failure) and has sampling error in small routes (B: 2–9% of mass, 30–130 pool responses).
- **Route definitions** — the B route lumps refusal-adjacent, generic and one-descriptor answers; route-level errors for B are the noisiest.
- **Retention** — distillation to the base on 256 sequences, λ = 0.1; sets the equilibria of §5.4 and makes P4 non-discriminating. The fruit world's default LM retention was not tested against L3.
- **Benign stand-in, 243k-weight model, one request** — as in 009–040; what is tested is how suppression of one form spreads through a representation.
- **Not run:** Stage C (hierarchy model), Stage D (SmolLM2), Stage E (039 additions), L3′ (restart from checkpoints).

# 8. Next steps

- **Theory:** derive the Adam trajectory (spec §6.5) beyond the first step: gradient flow with a diagonal preconditioner set by the second-moment estimate; predict when Adam's late path approaches the lookup table.
- **Simulation:** P4 redone at a retention strength where the equilibrium lies past the separation point ($\lambda \approx 0.3$ for DPO); kernel change with fixed centring and more samples; an SGD-with-momentum arm to separate momentum from normalisation.
- **Toward real experiments (039 / Stage D):** on SmolLM2-360M, run DPO and RL with SGD and with AdamW at matched explicit suppression and compare the implicit route; prediction: SGD drains the non-naming route more than AdamW, by a margin that eq. (16)'s first step predicts in sign.
