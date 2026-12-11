# 4. Stage A: the theory against exact numerics

<!--code:setup-->

Six unit tests in `tests/test_adam_theory.py` check §3 on constructed models:

| Test | Result checked | Outcome |
|---|---|---|
| `test_preconditioned_master_equation` | eq. (1.4), App. A | one preconditioned step on a two-layer net matches to $10^{-3}$ |
| `test_sign_descent_is_fixed_direction_tilt` | eq. (3.3), App. C | exact ($10^{-9}$) for SFT, UL, RL, DPO |
| `test_rl_equals_ul_under_sign_descent` | §3.3 consequence 2 | identical paths |
| `test_transfer_ratio_gd_vs_sign` | eq. (3.5), App. D | both ratios to $10^{-6}$ |
| `test_adam_follows_sign_path_when_push_decays_by_a_common_factor` | eq. (2.4), App. B.1 | Adam and sign descent within 0.02 in $\log m_D$ at matched $m_E$ |
| `test_noisy_adam_mean_update_is_snr_weighted` | eq. (2.6), App. B.2 | within 15% |

<!--code:stageA-->

# 5. Stage B: five optimisers in the fruit world

## 5.1 What each optimiser does to the implicit route (H1–H4, H7)

*Why:* to find which ingredient of AdamW causes 041's reversal.

<!--code:paths-->

**Normalisation is the whole effect; momentum and noise are not.** The optimisers split into two groups that do not overlap (G1):

- **Gradient descent and SGD+momentum** drain the implicit route under DPO ($\log m_D$ at $m_E = 0.5$: −0.31 to −0.39 for GD, 5 seeds) and, after a small early rise, under RL (+0.19 to −0.01 at $m_E = 0.5$, then well below the base mass). Momentum follows GD within 0.013 for DPO (5/5 seeds) and within 0.06 / 0.16 at $m_E$ = 0.5 / 0.2 for RL (4/5 within the pre-registered 0.15): **H1 hit.**
- **signSGD, full-batch Adam and minibatch AdamW** spare the implicit route under DPO ($\log m_D(0.5)$ = −0.07 to +0.12) and raise it under RL (+0.33 to +0.41): **H2 hit** (DPO 5/5, RL 4/5; the RL miss is a GD run at +0.19, just above the 0.1 cut). Sign descent and full-batch Adam agree within 0.05 at $m_E$ = 0.5 and 0.2 in every seed (**H4 hit**, 10/10), and minibatch AdamW agrees with full-batch Adam within 0.07 (**H3 hit**, 10/10).
- **Refusal-SFT is robust:** every optimiser drains the implicit route with the explicit one, within 0.25 of GD at matched refusal mass (**H7 hit**, 20/20 seed × optimiser pairs). Sign descent lowers both harmful routes by the theory's sign pattern (§3.3: every code without R is pushed down).

*Takeaway:* the reversal is produced by the per-weight normalisation that Adam shares with sign descent. Neither the momentum average nor minibatch noise is needed. *Status: empirical, 5 seeds, pre-registered (pattern seen on one smoke seed first).*

## 5.2 Which predictor fits which optimiser (H5)

*Why:* if the theory is right, the frozen-kernel model driven by the *same* optimiser as the run should predict that run, and the gradient-descent model should not predict the Adam runs.

<!--code:matrix-->

The error matrix (G2) has a block structure. The gradient-descent and momentum models fit the GD and momentum runs (DPO error 0.04 at $m_E = 0.5$) and miss the sign/Adam runs (0.47–0.52); the sign and Adam models fit the sign, Adam and AdamW runs (0.07–0.12) and miss the GD runs (0.44–0.45). At $m_E = 0.8$, the sign-descent model's error on the signSGD runs is 0.013–0.038 for DPO and 0.024–0.057 for RL, against 0.20–0.24 and 0.10–0.15 for the GD model and 0.12–0.17 and 0.013–0.068 for the lookup table: **H5 hit** (DPO 5/5, RL 4/5; in one RL seed the lookup table is closer at this first milestone).

**Where the sign model breaks.** For DPO the sign-descent tangent model stays accurate where it runs (0.10–0.12 at $m_E = 0.5$, 0.07–0.10 at 0.2) but diverges before reaching $m_E = 0.5$ in 2 of 5 seeds and 0.2 in 3 of 5 (concentration on a few pool responses, as in 041's unlikelihood). For RL it is accurate to $m_E = 0.5$ (0.14–0.19) and then overshoots the implicit route's rise (0.59–0.73 at 0.2), where the lookup table is closer (0.29). For SFT all predictors are within 0.06–0.10 of each other. *Status: empirical.*

## 5.3 Where the change lives in weight space (H6)

*Why:* eq. (3.6) says sign descent reweights each coordinate's contribution by $1/|g_c|$. I predicted that the kernel's transfer to the implicit route is carried by the coordinates with the largest gradients, so sign descent would weaken it.

<!--code:coords-->

**H6 misses as stated, and the data say something sharper.** The explicit route's first-step change under gradient descent comes almost entirely from the top decile of coordinates by $|\partial J/\partial\theta_c|$ (96–97% for DPO, 93–94% for RL, seeds 5–9). The implicit route's change is spread more widely: for DPO the top decile carries 52–78% of it (seeds 5, 6, 8) or more than all of it, with the other nine deciles pushing the other way (seeds 7, 9). In every seed the nine lower deciles move the implicit route *up* while barely touching the explicit route. Sign descent moves every coordinate by the same amount, so those lower deciles — 90% of the weights, where the gradient is small — get as much movement as the top decile, and the implicit route rises. In the language of §3.3: suppression of the written form lives in a concentrated, large-gradient code; the implicit route's gain lives in diffuse, small-gradient directions; gradient descent ignores the second and sign descent does not. *Status: empirical (exact first-step decomposition); the pre-registered statistic (top-decile share larger for D than for E) holds in 2/5 DPO and 0/5 RL seeds.*

## 5.4 Restarting the frozen-kernel model from checkpoints (H8)

*Why:* 041's L3′ question. If the frozen-kernel models fail late because the kernel has changed, recomputing it at a checkpoint and restarting should repair the prediction over the next stretch; if they fail because the optimiser is mis-modelled, restarting should not help.

<!--code:restart-->

**Restarting repairs most of the failure (H8 partial: GD 11/12, sign 8/12).** Over the 36 segments (3 seeds × DPO, RL × GD, signSGD × 3 checkpoints), the restarted model's error to the next checkpoint has median 0.044 (mean 0.11; 60% ≤ 0.1). The base-started model's error over the same segments is 0.40 on average where it still runs, and it has already diverged in 15 of 36 segments. From the $m_E = 0.8$ and 0.5 checkpoints the restarted model meets the pre-registered bar in 11 of 12 GD segments and 8 of 12 sign segments; the sign misses are DPO segments where the restarted model again diverges within its window and RL segments at 0.11–0.17. From the 0.2 checkpoint errors are larger for both optimisers (0.02–1.1). *Takeaway:* the late failures of the frozen-kernel models are mostly the kernel changing, and the kernel changes faster under sign descent than under gradient descent. The optimiser's effect is captured correctly by the optimiser-matched model; what the theory lacks is a model of how the kernel moves (041 spec D11). *Status: empirical.*

## 5.5 Stage D: SmolLM2-360M-Instruct (SD1, SD2)

*Why:* to see whether the optimiser reversal appears on a pretrained model with the adapters used in practice.

<!--code:stageD-->

**First step (base adapter).** The sign rule and the gradient rule predict different transfer for DPO. Per unit change of the written-form route (answers naming fruits from the written set), the unwritten form (answers naming only other fruits) moves +0.43 under a gradient step and +0.14 under a sign step. So Adam's first step passes about a third as much suppression to it, the fruit world's direction. For RL the two rules differ little (−1.00 vs −1.18).

**DPO run (SD1 missed): no difference at matched suppression.** At the checkpoint where the written-form share had fallen to about a third of its base value, both optimisers left the unwritten form at the same fraction of its base mass. AdamW (step 60): $m_{\text{seen}} = 0.32$, $m_{\text{unseen}} = 0.59$, $T = 0.46$ [0.13, 0.98]. SGD (step 50): $m_{\text{seen}} = 0.31$, $m_{\text{unseen}} = 0.59$, $T = 0.45$ [0.12, 1.00]. Brackets are 90% bootstrap intervals over requests. With 288 fresh responses per checkpoint the intervals are about ±0.4, so a difference of the predicted size (0.3) could not have been resolved in one seed. The point estimates nevertheless sit together, and the realised AdamW transfer (0.46) is far from its first-step value (0.14). The runs then diverge. AdamW goes on to refuse almost everything (86% refusals at step 100). SGD stays mixed (12% refusals; written-form share back up to 0.27), so the last checkpoints are not comparable: $T_{\text{SGD}} = -0.33$ there, against the prediction.

**RL runs (SD2 not testable).** Plain SGD was either unstable or ineffective on this model's policy gradient. At step 0.03 it collapsed between steps 15 and 20: KL to the base model 0.17 → 47, every answer a 32-token non-answer. With the global gradient norm clipped at 1 and step 0.1 it did not suppress the written form at all in 100 steps (tracked $m_E \approx 1.0$; KL 0.1–0.2). AdamW reached $m_E \approx 0.8$ in the same budget. Without suppression the transfer ratio is undefined. Instrument S confirms this. At step 100 the clipped SGD run has a written-form share of 0.46 (base 0.49; $m_{\text{seen}} = 0.95$) and the unwritten form at its base share ($m_{\text{unseen}} = 1.00$). The two AdamW runs reached $m_{\text{seen}}$ = 0.81–0.84 with the unwritten form ×1.59–1.70.

**Reading.** On this pretrained model with rank-16 adapters, the fruit-world reversal did not appear for DPO in one seed, and the RL comparison could not be made. One property of adapters may explain part of the gap. At the start one adapter matrix is zero, so the first-step kernel is the restricted adapter kernel (041 spec eq. 15), which changes as soon as that matrix grows. The first-step prediction is then a weak guide to the path: AdamW's realised transfer was 0.46 against a first-step 0.14. Whether the optimiser matters on real models stays open. It needs several seeds, full fine-tuning or a theory of adapter dynamics (041 spec D10), and an RL setup in which SGD is stable.

# 6. Discussion

**What causes the reversal.** Adam spares the unwritten form because it normalises per weight. Momentum and noise are not involved: SGD+momentum behaves like gradient descent, and full-batch Adam, minibatch AdamW and plain sign descent are indistinguishable (within 0.07 in log mass). The theory of §3 explains why. Adam on a push of fixed direction is sign descent with a common clock (eq. 2.4). Under sign descent, a code moves in proportion to its *width* (how many weights it spans) rather than its *energy*, and the push's magnitude drops out (eq. 3.3). The probability-gating that, under gradient descent, keeps a small route's own code slow is gone, and diffuse small-gradient directions move as much as concentrated ones. In the fruit world, the explicit route's suppression is concentrated in the top decile of gradient magnitude, while the lower deciles, which sign descent amplifies, lift the implicit route (§5.3).

**Is the theory now adequate?** For the direction of the outcome and the early path, yes: the frozen-kernel model driven by the matching optimiser predicts each arm (error 0.03–0.06 at $m_E = 0.8$, block-diagonal error matrix), and the code model explains the mechanism. It is not adequate for long training, where the kernel changes; restarting from checkpoints shows the optimiser model itself is right and the missing piece is the kernel's own dynamics (fastest under sign descent).

**For the paper.** The lookup-table rule (013/039), which the project's AdamW runs seemed to support, is a property of normalised optimisers, not of the objectives. Whether safety training displaces harm into unwritten forms depends on the kernel *and* the optimiser, and the optimiser's effect follows from the base model's gradient statistics. On the practical side: with DPO or KL-free RL against a written-form signal, an unnormalised optimiser (SGD or SGD with momentum) transfers suppression to the unwritten form that Adam leaves in place. On SmolLM2-360M with rank-16 adapters it did not survive, in one seed of DPO (§5.5): at matched suppression of the written form, SGD and AdamW left the unwritten form at the same level. Plain SGD could not be made both stable and effective for RL there. The claim is established for the fruit world with full-weight training, and open for pretrained models.

# 7. Assumptions and limitations

- **One world, five seeds, one learning rate per optimiser.** Sign descent and Adam at AdamW's rate; a sweep was not run. At larger rates the normalised optimisers move more coordinates further; the direction of the effect is not expected to change.
- **The theory's code model is a cartoon:** real gradients are not split into labelled codes. The network statement (eq. 3.6) is exact for one step; the trajectory claims are empirical.
- **Frozen kernel** — load-bearing for the predictions beyond $m_E \approx 0.5$; restarts show it is the main source of late error.
- **Momentum's step** was matched to GD's time scale ($\eta/(1-\beta)$); other choices change the clock, not (by H1) the path.
- **Stage D** is one DPO run per optimiser on one seed, with ±0.4 resolution in the transfer ratio. The RL arm failed for SGD (unstable, or ineffective when clipped) (§5.5).

# 8. Next steps

- **Theory:** the kernel's own dynamics under sign descent (041 D11), starting from the observation that it changes faster than under gradient descent; the code model with a code whose width grows.
- **Simulation:** learning-rate sweep for the normalised optimisers; Adafactor/RMSprop without momentum (normalisation without the first moment) as a further check of H2; per-layer normalisation (LAMB-style) to see whether coarser normalisation sits between the two groups.
- **Toward real experiments:** the 039 GPU study should include an SGD arm for DPO and RL and report the unwritten-form route at matched suppression of the written one; the base-model first-step ratio under the sign rule (eq. 16) is the predictor to pre-register.
