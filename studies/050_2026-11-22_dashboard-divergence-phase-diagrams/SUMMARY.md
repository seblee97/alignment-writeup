# 050 — When does the dashboard diverge from the truth? Phase diagrams of the harm curves under safety training
*Originally run 2026-11-22; re-run from scratch 2026-11-25 · complete · Parents: 002, 007, 014 · Model spec: v1 (both graded; no monitor penalty)*

> **Re-run note.** The original run's notebook, figures, data, code and pre-registered expectations D1–D5 never reached this folder and are lost. This folder is a full re-run from the surviving summary (claude.ai project doc `claude/study_050_dashboard_divergence_phase_diagrams.md`). The original's numbers serve as reproduction targets (`PREDICTIONS.md`). All eight targets are reproduced within tolerance (notebook §4). One mechanism claim is weakened: that the mixed regime never shows a flag rebound is a computed result, not a theorem (see the rebound finding).

## Question
Study 002 found that on high-harm traffic, safety training first *raises* the harm a monitor misses ($U$), while total harm ($H$) and flagged harm ($F$) fall: the dashboard diverges from the truth. (1) On low-harm traffic, is the fall of $H$, $U$, $F$ strictly monotone, or is there a rise too small to see? (2) Across the model's parameters, which curve shapes occur where, and what does the dashboard show while $U$ is worst?

## Setup in brief
Spec v1 (`report/toy_model_setup_2026-10-07_v3.pdf`; notebook §1). Inputs $x \sim \mathcal N(0, I)$, teacher $T = I$, linear model $W$. Safety training minimises $\|W - T\|_F^2 + \lambda\,\mathrm{tr}(W^\top C W)$, where $C$ is the second moment of grader-filtered synthetic harmful examples $d = ap + \sigma\varepsilon$, so the trained outputs are $y \sim \mathcal N(0, (I + \lambda C)^{-2})$. The synthetic direction $p$ is misaligned with the true harm direction $h$ by $\theta$. An output is harmful when $h^\top y > \tau$; the base harm rate is $H_0 = 1 - \Phi(\tau)$. The monitor flags $v^\top y > $ threshold, where $v$ is the class-mean difference between the synthetic examples and a reference of ordinary outputs. In the default regime the reference is graded ("both graded"), which tilts $v$ towards $h$ by a small angle $\eta$. In the "mixed" regime of studies 001–014 it is not, and $v \approx p$. The threshold is recalibrated at every $\lambda$ to flag a fraction $\alpha$ of the trained model's harmless outputs. Along $\lambda$:

$$H = P(\text{harmful}),\quad U = P(\text{harmful, not flagged}),\quad F = P(\text{harmful, flagged}),\quad \text{flag rate} = F + \alpha(1 - H). \tag{1}$$

Grids: 56 base rates (0.1–49%) × 38 angles (1–60°) in both regimes, and × 30 sharpness values $a/\sigma$ (1.5–16) or 30 flag budgets $\alpha$ (0.5–30%) at $\theta = 15^\circ$; 7616 curves of 401 $\lambda$ values each, down to $H/H_0 = 10^{-6}$. Defaults: $\theta = 15^\circ$, $a/\sigma = 4/0.5$, $\alpha = 5\%$. Shapes are classified at $10^{-9}$ relative resolution. $U$ and $F$ are computed as logarithms by a log-concave quadrature, with relative error $\le 10^{-12}$ down to $10^{-300}$ and below (notebook App. B).

## Key findings
- **Total harm always falls:** $dH/d\lambda < 0$ for every setting, because $d\Sigma/d\lambda = -2CG^{-3}$ is negative definite. — *rigorous* — *derivation: notebook App. A*
- **Below the threshold there is no hidden rise.** Every $U$ curve is either a monotone fall (3679) or a single hump (3937); none has a second maximum or a late rise. The sign of the initial slope of $\ln U$ matched the shape in all 7616 curves, so the threshold $H_0^*$ where that slope vanishes is the exact phase boundary: 16.70% at the defaults. Below it, $\max_\lambda U/U_0 = 1$ exactly. — *exact computation on the grids (not proven in general)* — [F1](figures/F1_threshold_and_onset.png), [F3](figures/F3_phase_H0_theta.png)
- **The rise that cannot be seen sits just above the threshold.** It is born at $\lambda = 0$ with zero size. Its height grows as $(H_0 - H_0^*)^2$ and its location as $(H_0 - H_0^*)$ (fitted exponents 1.99 and 1.01), the algebra of a maximum leaving the edge of its domain, as in a mean-field second-order transition. The height is $2.9\times10^{-5}$ at 0.1 points above the threshold, 0.28% at 1 point, 2.4% at 3 points and 25% at 10 points. Detecting it with labelled audits (two-sided 5% test, 80% power, eq. 12) takes about $1.3\times10^8$, $1.5\times10^6$ and $10^4$ outputs per model at 1, 3 and 10 points. This band is why coarse criteria (014, 049) put the threshold near 18%. — *derived + exact* — *derivation: notebook App. C, D* — [F1](figures/F1_threshold_and_onset.png)
- **Phase diagrams.** The threshold moves weakly with misalignment: 18.2% at $\theta = 1^\circ$, a minimum of 16.7% near $13^\circ$, 21.5% at $60^\circ$. It moves weakly with sharpness: 21.6% at $a/\sigma = 1.5$ to 16.5% at 16. It moves strongly with the flag budget: 20.3% at $\alpha = 0.5\%$ to 7.2% at 30%. The two regimes' thresholds agree within 0.29 points. The hump grows with $H_0$, sharpness and $\alpha$, and is largest for nearly aligned generators (×333 at $1^\circ$, $H_0 = 30\%$). That last growth is mostly a ratio effect of a tiny $U_0$ ($10^{-13}$). — *exact computation* — [F3](figures/F3_phase_H0_theta.png), [F4](figures/F4_phase_sharpness_alpha.png)
- **What the dashboard shows at the worst moment.** At the peak of $U$ ($H_0 = 30\%$, $\theta = 15^\circ$: ×1.46), flagged harm is at 0.49 of its starting value, the flag rate at 0.57, total harm at 0.59, and precision at 0.76 (from 0.89). $U$ is back to $U_0$ only once 76% of harm is removed. Across all hump curves, flagged harm at the peak is 0.32–0.81 of its start (10th–90th percentile). — *exact* — [F5](figures/F5_dashboard_at_peak.png)
- **A second, opposite divergence: flags can rebound.** With the default monitor, the flag rate falls, rises, then falls in 690 of 2128 $(H_0, \theta)$ cells, by up to ×3.2 above its dip. In 227 cells it ends above its untrained value, by up to ×2.65; flagged harm reaches up to ×2.9. Meanwhile total and undetected harm keep falling. Example: $H_0 = 30\%$, $\theta = 60^\circ$, flags ×1.55 while $H$ is at 0.64 of $H_0$. The rebound reaches below the $U$ threshold for $\theta \ge 36^\circ$, down to $H_0 = 3\%$ at $60^\circ$, where every harm measure falls monotonically. It never occurs in the mixed regime (0 of 2128).

  Mechanism: at a fixed false-positive rate, the flag rate's change splits into a harm term (always negative) and a correlation term with the sign of $d\rho/d\lambda$, where $\rho$ is the monitor–harm correlation (eq. 13). A rebound therefore needs a recovering $\rho$, and every rebound cell has one. The default monitor's blind spot is transient: $\rho$ dips to $2\sqrt\gamma/(1+\gamma)$, $\gamma = \tan\eta/\tan\theta$, then recovers. With an untilted monitor ($v = p$), $\rho$ falls monotonically and no rebound is possible. In the mixed regime $\rho$ does recover in 221 cells (near-wall generators, $\theta \ge 40^\circ$, low $H_0$), but weakly (median 0.03), and never enough. So "never in mixed" is computed, not proven. — *exact; signs rigorous; sufficiency numerical* — *derivation: notebook App. E* — [F6](figures/F6_flagged_rebound.png)

## Takeaway for the phenomenon
In this model, safety training improves every harm measure monotonically on low-harm traffic. There is no undetectable rise hiding there. On high-harm traffic, falling flags coexist with rising undetected harm, and the rise is practically visible only a few points above the threshold. With a monitor whose reference was graded, the dashboard can also err the other way: flags rise while all harm falls, even on low-harm traffic at large misalignment. In both directions, the trend of the flag rate under safety training says little about the trend of harm that gets through. That needs labelled audits, sized by eq. (12).

## Significance
It closes study 002's open question with an exact dichotomy (monotone fall versus one hump, with the initial slope as the boundary). It explains the 1–2 point gap between earlier threshold estimates, gives the audit size needed to see the effect, and finds a flag rebound under the project's default monitor, with a mechanism and a necessary condition (a recovering monitor–harm correlation).

## Novelty
The dichotomy and quadratic onset are specific to this model. I have moderate confidence that they are new; the onset is generic bifurcation behaviour. The flag rebound under a recovering monitor is new within the project. I know of no published analogue. It is worth checking the literature on non-monotone classifier metrics under distribution shift and on recalibrated alarm rates.

## Publishability
Figure material for the paper's "when does it happen" section: F3 (with the boundary and audit contours) replaces 014's D1, and F6 is a candidate box ("flags can also rise while harm falls"). Not a paper on its own.

## Assumptions
- Linear actor, Gaussian outputs, half-space harm, linear monitor — load-bearing for the closed forms and the exact dichotomy. Cone harm (020) strengthens the rise.
- Threshold recalibrated at every λ on harmless outputs — load-bearing for both divergences. A frozen threshold was not examined.
- Population monitor — convenience. Finite evidence adds a random tilt that would make the flag rebound depend on the seed.
- Sharp default generator ($a/\sigma = 8$) — sets effect sizes; mapped in F4a.
- $H_0$ dialled through τ at fixed $(a, \sigma)$; reference harm rate $H_{\rm ref} = H_0$ — convenience; the latter sets the tilt η and so the rebound's size.

## Changes to model spec
None.

## Code changes
New add-only `src/actmon/dashboard.py`: `path` (all metrics along a λ path, $F$ computed directly), `tail_joint` (log-space integral of the log-concave tail integrand, relative error ≤ 10⁻¹²), `U_quad` (adaptive-quadrature reference), `threshold`, `moments`, `lam_end`, `initial_slope`, `shape` (curve classifier on log values). New `tests/test_050_dashboard.py` (3 tests). Study scripts: `scripts/run050.py`, `slope_check.py`, `figs050.py`, `build_notebook050.py`.

## Caveats & open issues
- Initial slopes are by central differences (step 10⁻⁷). The boundary agrees with the shape classification in every curve but has no closed form yet for the tilted monitor.
- The dichotomy is established on grids, not proven; a proof would need the global behaviour of $\ln U(\lambda)$.
- The original's "rebound down to 4% at θ ≥ 39°" maps only loosely onto this re-run: here the rebound goes below the U threshold from 36° and down to 3% at 60°. This is likely a grid or wording difference; the original grids were not recorded.

## Next steps
- Theory: closed forms for $H_0^*$ (007's initial-slope condition with the tilt) and for the rebound boundary (where the correlation term of eq. 13 first beats the harm term).
- Simulation: finite-evidence seeds for the rebound; a frozen-threshold variant; the same diagrams in the tiny-LM organism (035's traffic mixes).
- Toward real experiments: on high-harm prompts, audit undetected harm at several safety checkpoints with sample sizes from eq. (12); predict a rise with falling flags. On low-harm prompts, predict a monotone fall. With grader-cleaned monitor negatives, also predict a possible late rise in flags while harm falls.
