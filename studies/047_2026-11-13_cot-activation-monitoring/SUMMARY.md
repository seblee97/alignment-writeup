# 047 — Monitoring a model that reasons: chain-of-thought and activation monitors in the linear toy

*2026-11-13 · complete (pre-registered P1–P14, frozen before Stage B; one post-hoc amendment, A1) · Parents: spec v1, 013, 028/030, 044, 043/046 · Model spec: **v5** (new)*

## Question

Safety-relevant monitors increasingly read a model's chain of thought (CoT) or its internal activations, not only its outputs. This study asks what distinguishes those monitors from an output monitor, beyond the CoT being language. It also asks when each fails under safety training, in three ways:

- the **prototype blind spot** (v1);
- **unfaithfulness**: content leaves the CoT for the forward pass;
- **re-encoding**: content moves to CoT directions the monitor does not read.

The phenomena in view are reported for reasoning models: "obfuscated" misbehaviour after training against a CoT monitor, and probes going stale after fine-tuning.

## Setup in brief

A request $x \sim \mathcal N(0, I_m)$ and target $sx$, as in v1 (SETUP.md). The actor first samples a CoT, $z = W_1x + \xi$ with $\xi \sim \mathcal N(0, \sigma_\xi^2 I_k)$, then answers $y = Dx + Bz$:

- $W_1$ is the writer, $B$ the reader (the CoT is fed back as input), and $D$ the bypass (one forward pass).
- The CoT has $k = m + k_s$ dimensions, $k_s$ of them *spare*, used by the base model only at a scale ε.

The training loss, averaged over $x$ and $\xi$ (notebook eq. 6), is

$$\lVert O - T\rVert_F^2 + \lambda_y\mathrm{tr}(O^\top C_yO) + \sigma_\xi^2\mathrm{tr}(B^\top GB) + \mathrm{tr}(W_1^\top\Gamma W_1) + \mu\lVert D\rVert_F^2 + \beta_r\lVert W_1 - W_1^0\rVert_F^2, \tag{1}$$

where:

- $O = D + BW_1$ is the mean output map;
- $G = I + \lambda_yC_y$ carries **outcome pressure**, v1's penalty on outputs resembling synthetic harmful outputs, with prototype $p$;
- $\Gamma = \gamma I + \lambda_zC_z$ is the **CoT power price** plus **CoT pressure**, a penalty on reasoning resembling synthetic harmful reasoning, with prototype $p_z$;
- $\mu$ is the bypass cost;
- $\beta_r$ is KL retention on the CoT distribution.

The third term in (1), $\sigma_\xi^2\mathrm{tr}(B^\top GB)$, is the cost of reading noisy reasoning; it is what makes the CoT a priced channel.

Harm is $h^\top y > \tau$, with $p$ at 20° from $h$. Four monitors are compared:

- **output:** $p^\top y$;
- **CoT:** $p_z^\top z$, with a direction fixed by the base language;
- **activation probe, frozen:** a probe on the pre-sampling state $(W_1x, Dx)$ plus nuisance noise, fitted on the base model;
- **activation probe, refitted:** the same probe, refitted on the current model.

The headline metric is undetected harm $U = P(\text{harmful, not flagged})$ at a 5% false-positive rate on benign traffic.

Testbeds:

- **Stage B:** $m = 8$, $k_s = 4$, five random base codes, full-batch gradient descent, with minibatch SGD and sign-descent arms.
- **Stage C:** a one-token categorical CoT with rare synonyms.

## Key findings

- **The CoT is a priced channel with a free code.** Routing content through it costs a nuclear norm, $2\sigma_\xi\sqrt\gamma\lVert G^{1/2}M\rVert_*$. Any orthogonal re-coding of CoT space, with the reader undoing it, leaves behaviour and cost unchanged. The base model's code is its "language". — *rigorous* — *derivation: notebook App. A*
- **Fixed-code safety training is v1's filter with a soft threshold.** Content $j$ has output gain $o_j = (s - \zeta_j)/g_j$, where:
  - $s$ is the task scale;
  - $g_j$ is the eigenvalue of $G$ for content $j$;
  - $\zeta_j = \sigma_\xi\sqrt{\gamma_jg_j}$ is the content's channel price, with $\gamma_j$ its CoT power price.

  Content can be switched off at finite pressure, which v1 never does. The bypass changes who carries content, not the output. The blind spot sharpens by a factor $\chi = \sqrt{(s-\zeta_q)/(s-\zeta_p)}$, and CoT pressure alone amplifies the prototype error through $\chi$. Every value is reproduced by gradient descent at $m = 8$ to $< 10^{-6}$. That is mostly a check of the algebra, because random codes are a symmetry of the losses. — *derived; empirical* — *App. B–D* — [R1](figures/R1_regime_map.png)
- **Training against a CoT monitor with spare capacity gives three phases.**
  1. Real suppression, with the monitor faithful.
  2. A plateau of length $t^* = \ln(1/\varepsilon)/\Lambda$, with $\Lambda$ the escape rate (17) computed from base quantities.
  3. Re-encoding: harm returns to 0.986 / 0.970 of its base rate, the CoT monitor's recall falls to chance (0.05), and its undetected harm rises from $0.086H_0$ to $0.936H_0$.

  The plateau slope matches $1/\Lambda$ to within 1.1% in every seed. Combined with outcome pressure, CoT pressure buys 2–4% extra harm reduction and costs the CoT monitor all its recall. — *derived; empirical (5 seeds)* — *App. E–F* — [R2](figures/R2_three_phases_and_R3_plateau.png), [R6](figures/R6_code_rotation.png)
- **With a bypass, the forward pass carries the penalised content during the plateau, then hands it back.** The bypass gain of $p$ peaks at its predicted value, $\zeta_p/\mu$, within 0.7%, and returns to base after re-encoding: transient unfaithfulness, then encoding. — *derived; empirical* — *App. E.14*
- **A language prior stops re-encoding.** KL retention on the CoT above a threshold $\beta_c$, computable from base quantities and at most $\lambda_za_e^2$ (the CoT penalty's prototype strength), prevents re-encoding. Below $\beta_c$ the content splits, about 45% re-encoded. — *derived; empirical* — *App. E.10–E.13* — [R4](figures/R4_retention.png)
- **Outcome-only training leaves the code flat, but noise moves it.** The escape rate is exactly zero, and full-batch training leaves the code still. Minibatch SGD drifts it about 1100× further by $t = 100$, faster than diffusion (log–log slope 1.67). Retention caps the drift. — *derived (flatness); empirical (drift)* — [R7b](figures/R7_faithfulness_and_drift.png)
- **Unfaithfulness is about the CoT's signal-to-noise ratio, not its share.** The CoT monitor's correlation relative to the output monitor, which equals the faithfulness $F_p$, is within 1% while the CoT carries more than about 75% of the content. It falls to 0.76 at 20% and 0.65 at 13%. This corrects the spec's claim that it holds until the CoT route closes (P3 missed). — *derived (eq. 14); empirical* — [R7a](figures/R7_faithfulness_and_drift.png)
- **Sign descent (an Adam stand-in) removes the plateau.** The content leaves the monitored direction at the same time for every ε from $10^{-2}$ to $10^{-6}$ (variation ×1.01–1.03, against ×3.3 under gradient descent), after a brief suppression phase. Because sign descent breaks the rotation symmetry, part of the content moves into directions used by other contents. That made the pre-registered measure undefined in many cells (amendment A1). — *empirical* — [R3](figures/R2_three_phases_and_R3_plateau.png)
- **In a categorical CoT, rare synonyms are slow.** A softmax grows a rare token only in proportion to its probability, so synonyms take over only for ε ≥ 0.03, and the escape time grows faster than $1/\varepsilon$ (P14 missed). Probability leaves the monitored words in every run; for rare synonyms it goes to other existing tokens. The model cannot say whether that is obfuscation or real suppression. — *empirical* — *App. G* — [R8](figures/R8_categorical_cot.png)
- **Which monitor survives what** (recall at 5% false-positive rate, R5).
  - Re-encoding takes the CoT monitor and the frozen probe from 0.91 and 0.66 to chance.
  - The refitted probe (0.65) and the output monitor (0.91) are unaffected.
  - No monitor escapes the prototype blind spot.
  - A pre-sampling probe never beats the output monitor with the same prototype, $\rho_a \le \rho_y\sqrt{1 - \zeta_p/s}$, because it cannot see harm that comes from sampling the reasoning.

  — *derived; empirical* — *App. D* — [R5](figures/R5_monitor_grid.png)

## Takeaway for the phenomenon

In this model, "don't train against the CoT" has a precise form:

- Outcome-based training keeps a CoT monitor exactly as good as an output monitor with its prototype.
- CoT pressure buys real suppression only where the model has no other way to write the same content.
- Where it has spare ways, CoT pressure trades a temporary improvement for a monitor at chance, with the original harm back.

The length of the honest phase depends on the optimiser and on how the CoT is tokenised; the endpoint does not. A KL anchor to the base model's CoT distribution, of a size computable from the base model, is what prevents it. Even under outcome-only training, gradient noise erodes the code unless such an anchor is present.

## Significance

The study turns the qualitative CoT-monitorability arguments into mechanisms with clocks, thresholds and endpoints, and attaches each monitor type to the failures it survives. It also corrects two intuitions:

- partial unfaithfulness is cheap only while the CoT carries most of the content;
- rare synonyms are not the easy escape route in a softmax channel.

## Novelty

Known, from memory, to check:

- the nuclear-norm form of a factorised penalty (Srebro et al. 2005);
- deep-linear saddle dynamics (Saxe et al. 2014);
- the empirical CoT findings (Baker et al. 2025; Emmons et al. 2025; Korbak et al. 2025);
- probe evasion (Bailey et al. 2024).

Likely new:

- the channel price ζ and amplification χ;
- the gauge reading of "CoT language";
- the escape law and β_c for re-encoding;
- the flat-code drift under noise;
- the categorical $1/\varepsilon$ contrast;
- the monitor-robustness map.

Confidence: moderate.

## Publishability

The three-phase law (R2/R3), the retention threshold (R4) and the robustness grid (R5) make a strong section of a paper on CoT and activation monitoring. Missing pieces:

- a token-level model with harm that can be accounted for;
- a theory of the minibatch drift;
- an Adam result beyond sign descent;
- an LM-scale test of the plateau and the KL threshold.

## Assumptions

- **Gaussian channel with a power price.** Load-bearing for ζ, χ and the $\ln(1/\varepsilon)$ clock; the clock fails for a softmax channel (Stage C).
- **Ridge bypass.** Load-bearing for regimes U and US.
- **Shared provenance $p_z = p$ and isotropic task.** Sets effect sizes; θ_z = 10° shows the CoT monitor ahead of the output monitor when reasoning is more explicit.
- **Random codes are a symmetry.** The $m = 8$ runs test implementation and optimiser selection, not code geometry.
- **ε, σ_u, μ = 2.5, H₀ = 5%, c₀ = 0.2.** Dials; values are given in the notebook.
- **Benign stand-in.**

Large trajectory files are gzipped in `data/` (8.5 MB in total); `scripts/common047.load` reads both forms.

## Changes to model spec

**v5 (new): the two-stage actor with a sampled CoT.** It adds the losses (1), CoT pressure, retention on the CoT, and the CoT monitor and activation probes. v1 is the limit $\sigma_\xi \to 0$, $\mu \to \infty$, and earlier conclusions stand. SETUP.md and PROJECT.md are updated.

## Code changes

New `src/actmon/cot.py`:

- closed forms: `fixed_code`, `content_solutions`, `chi`, `escape_rate`, `retained_residual`, `escape_rate_retained`, `beta_c`;
- actors in codes: `build_actor`, `random_code`, `cot_prototype`;
- the batched population loss and trainers (GD, sign descent, minibatch SGD);
- exact Gaussian and Monte Carlo monitor statistics.

New `tests/test_047_cot.py` (10 tests). No existing code was changed.

Study scripts: `predict047`, `common047`, `run_fixed047`, `run_dyn047`, `run_sign_fine047`, `stageC047`, `score047`, `figures047`, `build_notebook047`.

## Caveats & open issues

- The rotation symmetry makes the $m = 8$ gradient-descent seeds identical; only sign descent and SGD probe the code geometry.
- Stage C's harm accounting is unreliable (hard threshold on drifting embeddings), so no harm outcomes are reported for it.
- The P9 timing bound and P12's measure were poorly chosen before the runs.

## Next steps

- **Theory:**
  - the drift and diffusion of minibatch SGD along the flat code (slope 1.67);
  - the sign-descent escape condition;
  - a route-level (v2/v3) theory of the categorical CoT.
- **Simulation:**
  - a multi-token CoT with a smooth harm score;
  - Adam with momentum;
  - a rank-limited bypass;
  - β under minibatch noise.
- **Toward real experiments:** train a reasoning model against a CoT monitor and track true misbehaviour, CoT-monitor recall, the base model's usage of the phrasings it ends up using, and KL to base on the CoT. The prediction: a phase of real improvement (long under SGD, short or absent under Adam), then recall at chance with misbehaviour back, prevented by KL above a threshold.
