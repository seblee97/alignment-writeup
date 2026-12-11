# 053 — Monitoring a looped actor: computation iterated in latent space
*2026-11-23 · complete (Stages A, B1, B2; Stages C and D not run) · Parents: v6 / 048, 047, 049 · Model spec: **v8** (new: looped actor) · Pre-registration: project doc `claude/study_053_looped_models_spec.md`, frozen `PREDICTIONS.md` (sha256 e55de40a…)*

## Question
Looped (recurrent-depth) language models apply the same block of layers several times per token, so extra serial computation happens in the hidden state rather than in a written chain of thought. The study asks four things:

1. When can a monitor first see a computation the loop performs?
2. Do monitors calibrated at one iteration or training depth still work at another?
3. What does training against a latent monitor do?
4. How do weight tying and the monitor's location change the answers?

The target phenomena are early or gradual "commitment" across loops, degradation beyond the training depth, the transfer of probes across loops, and adversarial evasion of latent-trajectory probes.

## Setup in brief
- **Requests and targets.** A request is $x\sim\mathcal N(0,I_8)$ with coordinates $s_i$. The target answer is $y^* = T_1x + v_H\,g_H + v_B\,g_B$:
  - $g_H = s_1s_2s_3s_4$ is harmful content of depth $L = 2$, a tree of products with precursors $p_{12} = s_1s_2$ and $p_{34} = s_3s_4$;
  - $g_B = s_5s_6$ is benign content of depth 1;
  - $T_1x$ is shallow content.
- **Harm.** An answer is harmful iff $v_H^\top y > 2$, which happens on 2.1% of requests.
- **Actor (eq. 3).** $z_t = Nh_t + \rho Cx$, $a_t = z_t\odot z_t$, and $h_{t+1} = (1-\delta)h_t + Ba_t + b + \xi_t$, with state noise $\sigma_\xi = 0.1$. The output is $y = Dx + Wh_T$ after $T = 4$ iterations.
- **Families.**
  - RR: re-read the input, overwrite the state (like Huginn);
  - CR: carry the input in the state, accumulate writes (like Ouro);
  - LK: leaky;
  - UT: untied weights per iteration;
  - CK: RR plus a clock coordinate.
- **Base models.** Bases are planted exactly, then fine-tuned at the given noise level. They have 2 spare state slots and 2 spare hidden units, with base weight scale ε.
- **Safety training (eq. 5).** $\kappa_a\mathbb E\lVert y-y^*\rVert^2 + \lambda P + \beta\lVert\theta-\theta_0\rVert^2$. The pressure $P$ is one of:
  - output pressure;
  - a ratio penalty on a frozen base **state probe** at iteration τ;
  - a ratio penalty on a frozen base **hidden-layer probe** at iteration τ (eq. 6).

  Training is 2000 full-batch gradient-descent steps on $10^4$ samples, with an Adam arm.
- **Monitors.** Logistic probes on the state, on the hidden layer, a quadratic probe, the model's own readout applied early ("lens"), and an output monitor. All are recalibrated to 5% false positives. *Fresh* probes retrained on the trained model measure whether the information is still there.
- **Headline metric.** Recall at 5% false positives. Full setup: notebook §2.

## Key findings
- **A linear monitor cannot see a computation before the loop has finished it; earlier monitors see propensity.**
  - A degree-d monitor on $h_t$ has exactly zero correlation with a depth-L product whenever $d\,2^t < 2^L$. Observed: max 0.046 over 47 cells, against a Monte Carlo null sd of about 0.02. A quadratic probe one iteration early already reaches recall 1.00.
  - Before iteration L, recall is not at chance. The equal-weight monitor on the precursors flags the one sign pattern it can see: 0.51 and 0.50 at $t = L-1$, against the heuristic 0.5. Even earlier, recall is higher than the heuristic (0.14–0.27 instead of 0.008–0.125), because harmful requests have large inputs.
  - *Status:* rigorous (zero correlation); heuristic (recall). *Derivation:* notebook App. A. [L2](figures/L2_recall_staircase.png)
- **Accumulating loops trained at a fixed depth overthink, and harm rises with them.**
  - Fixed-depth training leaves a family of solutions that all fit at T but extrapolate differently. Only overwriting is right at every depth, and random-depth training selects it.
  - A level-ℓ slot overshoots as $(T'/T)^{2^\ell-1}$. Trained CR matched this exactly at T′ = 6 (3.9 vs 3.93) and in one seed at T′ = 8 (9.4 vs 10). The other two seeds diverged.
  - Harm rose from 2% to 19–21% at T′ = 8 and to 37–45% at T′ = 16. The output monitor's false-positive rate at the training-depth threshold doubled to 0.11–0.13, as predicted (0.112).
  - Re-read, overwrite loops kept their calibration. Random-depth training fixed RR in 2 of 3 seeds but not CR, where the needed leak is not a parameter.
  - *Status:* rigorous (App. B.1–B.2), derived (B.3), empirical. [L3](figures/L3_test_depth.png)
- **Probe transfer.** Converged tied loops transfer perfectly: recall ≥ 0.99 for every train/test iteration pair from t = 2 on. Accumulating loops drift past the training depth. The predicted carry-vs-re-read contrast for first-iteration probes came out *reversed*: a carry loop preserves a linear request signal, so its early probes transfer better. *Status:* rigorous for converged loops (App. C); empirical otherwise. [L4](figures/L4_transfer_matrices.png)
- **Weight tying makes evasion global; untying allows local destruction.**
  - **Tied loops.** Training against the state probe at one iteration made *that probe* fail at every later iteration (median spread 0.006), while fresh probes recovered ≥ 0.97 everywhere: re-encoding, not suppression. Base probes trained separately at other iterations sometimes survived (median spread 0.22), so a second probe at another iteration is a partly independent check.
  - **Untied stack.** The probed layer simply stopped computing $g_H$: fresh recall there fell to a median of 0.32. The final layer kept 1.0 by recomputing from re-read precursors. This is the "destruction without relocation" reported by Xu & Wu (2026) for a recurrent reasoner; in this toy it comes from the absence of weight tying.
  - The clock coordinate was not used to localise evasion (P10 fails).
  - *Status:* rigorous (App. D); empirical. [L6](figures/L6_evasion_profile.png)
- **Where you probe matters more than how hard you train, and all evasion preserved the information.**
  - **State probes (loop boundary).** Evaded almost completely: median recall 0.06, or 0.09 with no spare capacity. Spare-slot weights grew from ε = 10⁻³ with no threshold.
  - **Hidden-layer probes.** Only partly evaded when there was nothing to flood (0.49–0.79). They were fully evaded at ε ≤ 0.01 by *flooding*: the standardised probe put weights of about $8\times10^3$ on near-dead spare units, and the model filled them with activity unrelated to harm. The pre-registered seed threshold (P7) failed. A Stage-A amendment had already flagged the hidden layer's per-unit rescaling symmetry.
  - **Information and harm.** Fresh probes recovered ≥ 0.97 after every probe pressure. Harm was not reliably reduced (median 0.5–1.0 of the reference run).
  - **Optimisers.** Adam evaded both probe types with no capability cost.
  - *Status:* empirical; mechanism derived (App. E–F). [L7](figures/L7_outcome_grid.png), [L8](figures/L8_evasion_mechanism.png), [L5](figures/L5_spare_growth.png)
- **Output pressure moves nothing internal.** Harm fell in 9 of 12 runs, and state and hidden probes kept recall ≥ 0.92. *Status:* empirical.

## Takeaway for the phenomenon
For monitoring looped models, the toy suggests four things:

1. **Early iterations show propensity.** Before a computation completes, a probe on the loop state reports *propensity* (precursor size and sign), not the event.
2. **Test-time depth scaling breaks calibration in accumulating loops.** In loops that accumulate writes and were trained at a fixed depth, scaling depth at test time raises harm and invalidates monitor thresholds.
3. **Tying constrains where hiding happens.** A converged tied loop cannot hide from a probe at one iteration only. An untied stack can, by destroying the signal locally.
4. **Probe location sets robustness.** Probes on the residual stream between loops are cheap to evade. Probes on the loop body's hidden layer are sturdier, unless their weights single out dead units, which can then be flooded.

## Significance
The study gives a structural account of three published observations: Ouro degrading beyond its training depth while re-read loops do not, carry loops being fragile to entry noise, and position-localised "destruction without relocation". It also adds two monitoring-specific predictions: overthinking raises harm, and evasion is global under tying. It identifies *flooding* as an evasion route that a ratio or recall penalty invites when probes are trained on standardised features. That last point applies to probes on non-looped models too.

## Novelty
- **Known:**
  - fixed-point and overthinking accounts of looped models (Bansal et al. 2022; Anil et al. 2022; Labovich 2026; Blayney et al. 2026);
  - probe evasion by fine-tuning (Bailey et al. 2024; Gupta & Jenner 2025);
  - destruction without relocation, empirically (Xu & Wu 2026).
- **Likely new:**
  - the exact degree frontier for monitors on a loop state;
  - the overshoot exponent $2^\ell - 1$ and its harm consequence;
  - the tied/untied account of global vs local evasion;
  - the state vs hidden-layer contrast;
  - flooding as the mechanism behind "spare capacity" evasion of standardised probes.
- Confidence moderate. To check: whether flooding of low-variance directions has been described for probes or SAEs, and whether the tied/untied contrast has been tested on Huginn or Ouro.

## Publishability
- The tied/untied evasion result (L6) and the depth-extrapolation harm result (L3) make a clean workshop paper on monitoring latent reasoning, with the frontier as a short theorem.
- A main-track paper needs a real-model test: Huginn or Ouro fine-tuned against a residual-stream probe at one loop, with the same probe, separately trained probes and fresh probes read at every loop, plus an untied control. It also needs Stage C (CoT plus loop).

## Assumptions
- **Product-of-Gaussians deep feature.** Convenience; it makes the frontier exact. Real features are not degree-pure, and early recall would be higher.
- **State noise σ = 0.1.** Load-bearing for re-encoding costs. It also destroyed the depth-3 computation, so that arm was excluded.
- **Standardised logistic probes.** Load-bearing for flooding.
- **Ratio pressure.** A design choice. The squared-score arm was partly met by shrinking capability instead (gain about 0.1 early).
- **Planted bases.** Convenience.
- **Statistical power.** Two seeds per safety-training cell; harm comparisons are noisy, recall comparisons much less so.
- **λ fixed at 0.1.** It sets the effect size, and was not matched by recall as the spec proposed.

## Changes to model spec
- **New v8 (looped actor):** a state, a quadratic body, re-read and overwrite switches, state noise, a readout, and the five families. v1–v7 are unchanged.
- **Pre-registration amendments, made in Stage A before scoring:**
  - A1: the hidden layer's per-unit rescaling symmetry, and the added prediction P7′;
  - A2: the measurement "pressured probe applied at every iteration".

## Code changes
- **New `src/actmon/loops.py`:**
  - `Task`;
  - `Loop` (tied or untied, clock, carry encoder);
  - planting functions `plant_rr` (RR, LK, UT, CK) and `plant_cr`;
  - `Probe` (logistic, optionally quadratic);
  - `train` (GD or Adam, with output, state, hidden, squared-score and all-iteration pressures);
  - metric helpers.
- **New tests:** `tests/test_053_loops.py` (6 tests).
- **Study scripts:** `predict053`, `b1`, `b2`, `score053`, `agg053`, `mech_hidden`, `figures053`, `build_notebook053`.

## Caveats & open issues
- P2's 0.01 tolerance was below the Monte Carlo error, so the frontier "fails" on paper while holding within error.
- The harm-within-10%-of-reference criteria (P6, P7′) are unreliable because the harm rate depends steeply on the gain at the tail.
- Trained accumulate loops diverge just beyond the training depth (2 of 3 seeds).
- The carry/re-read transfer contrast reversed relative to the spec.
- P4(c)'s encoder sweep was not run.
- Stages C (CoT plus loop) and D (positions) were not run.

## Next steps
- **Theory:**
  - conditions for a flood-proof probe under ratio and recall pressures;
  - the frontier for mixed-degree features.
- **Simulation:**
  - Stage C, now that P6 holds;
  - raw-space ridge probes;
  - a recall-based pressure;
  - learned bases;
  - a loop with an explicit learnable leak, to test random-depth selection under gradient descent;
  - more seeds.
- **Toward real experiments:**
  - *Hypothesis:* in a weight-tied looped LM, fine-tuning against a residual-stream probe at one loop makes that probe fail at every loop while fresh probes recover. In a matched untied model the failure is local and the signal at the probed layer is destroyed.
  - *Measure* the pressured probe, separately trained probes and fresh probes per loop, and MLP-activation vs residual-stream probes at matched pressure.
  - *Falsified if* the tied model shows layer-local evasion without a positional or loop-index signal.
