# 051 — Curved harm: when the relevant harm direction depends on where the outputs are
*2026-11-23 · complete (pre-registered; spec `claude/study_051_curved_harm_field_spec.md`, predictions hashed in `PREDICTIONS.md`) · Parents: 020, 014/019, 004, 005/010 · Model spec: v1 (both graded) with a curved harm rule · Code: standalone reimplementation (`src/actmon_ext/curved.py`), not the `actmon` package*

## Question
Every earlier result defines harm with a boundary whose normal (the harm direction) is the same everywhere. Real harm categories are conjunctions ("specific and actionable") or disjunctions ("any of several related harms"); geometrically, their boundaries curve. Then the harm direction is local, and safety training, by moving the model's outputs, changes where it is evaluated. Does this add a second rotation to the project's blind-spot mechanism, can one effective direction capture it, and which v1 conclusions change?

## Setup in brief
v1 toy (setup doc), restated. A request is $x\sim\mathcal N(0,I_{100})$ with target $x$ (isotropic teacher). The actor $y = Wx$ minimises $\lVert W-I\rVert_F^2 + \lambda\,\mathrm{tr}(W^\top CW)$, the task error plus λ times the mean squared similarity of its outputs to accepted synthetic harmful examples; $C$ is their uncentred second moment. So $W = (I+\lambda C)^{-1}$ and outputs are Gaussian. Synthetic examples are $d = a p + \sigma\varepsilon$ with $(a,\sigma) = (1.25, 0.5)$ (the "realistic" generator); a perfect grader keeps the harmful ones, and the benign reference is graded too. **New harm rule** (spec eq. 1): with $a(y) = h^\top y$ and $b(y) = h_\perp^\top y$ the coordinates along and across the true harm direction $h$ (at angle θ from the generator's direction $p$), an output is harmful iff

$$a(y) + \tfrac{\kappa}{2}\,\max(b(y),0)^2 > \tau_\kappa. \tag{1}$$

The boundary is flat where the generator samples ($b<0$) and curved with curvature κ on the side where surviving harm goes. κ < 0 is conjunctive (the harmful region is convex there); κ > 0 is disjunctive. $\tau_\kappa$ is recalibrated to hold the base harm rate $H_0$. Monitor: centroid probe (mean of accepted synthetic minus mean of graded reference), threshold at 5% false positives on the actor's harmless outputs. Headline: undetected harm $U = P(\text{harmful, not flagged})$ relative to no safety training, at task error ε = 5%. Grid: θ ∈ {10°, 20°, 35°} × $H_0$ ∈ {10, 25, 40}% × κ ∈ [−0.5, 0.5]. The problem reduces exactly to the $(p,h)$ plane, and every quantity is computed as a 1-D integral (notebook App. B–C), with Monte Carlo checks. An arm uses the symmetric (two-sided) parabola.

## Key findings
- **Curvature rotates the harm direction at the survivors, with the sign of κ.** The *design point* $y^*$ is the most probable harmful output, $\arg\min y^\top\Sigma^{-1}y$ on the boundary, where Σ is the actor's output covariance. Its normal makes an angle θ* with $p$. θ* starts at θ and moves away from $p$ for κ > 0 and toward $p$ for κ < 0, monotonically in ε, in 63/63 cases. At θ = 20°, H₀ = 25%, ε = 5%: θ* = 13°, 20°, 34° for κ = −0.25, 0, +0.25. The driver is that selective shrinkage slides $y^*$ along the boundary by $b^* = \tau\sin\theta\cos\theta\,(r^2-1)/(r^2\sin^2\theta+\cos^2\theta)$, with $r$ the ratio of shrinkage along $p$ to shrinkage across it. That distance is largest for good generators (it tends to τ cot θ). — *(2) rigorous for κ = 0; rotation first-order (right in sign, rough in size); exact numerically* — *notebook App. A* — [fig](figures/F1_design_point_angle.png), [fig](figures/F2_geometry.png)
- **The effect on undetected harm depends on whether safety training makes harm rare.** In the 6 worlds with H₀ ≤ 25%, $U(5\%)/U(0)$ increases with κ: disjunctive harm leaves 1.2–3× the flat-boundary residual (more at low base rates), and conjunctive harm leaves almost none. In the 3 worlds with H₀ = 40%, where safety training *raises* U, the order reverses (θ = 20°: ×2.6 at κ = −0.5, ×1.9 flat, ×1.3 at κ = +0.5). There curvature mostly changes the untrained baseline (±30%) and calibration, while U after training is nearly κ-independent (within 5%). I have no closed-form account of this regime. — *exact computation* — [fig](figures/F3_U_ratio_by_kappa.png)
- **Disjunctive harm lowers the base rate at which safety training starts to raise undetected harm**: 20% (flat), 18/17/15% at κ = 0.1/0.25/0.5, and 21–22% for κ < 0 (θ = 20°). — *exact computation* — [fig](figures/F7_flattening_and_threshold.png)
- **One effective direction is not enough.** Replacing the curved boundary by its tangent at $y^*$ (the first-order reliability method of structural engineering) meets the pre-registered tolerance in only 15/45 cases. It fails at λ = 0 by construction and wherever harm is common. Breitung's second-order correction improves the harm-rate estimate in 97% of cells. Along the path the curvature *seen by the outputs* (in whitened coordinates) collapses for κ > 0 but not for κ < 0. — *approximations scored against exact* — *App. E* — [fig](figures/F4_form_vs_exact.png)
- **Channels.** A Shapley split into evaluation (truth rule), evidence (grader rule) and calibration (τ) gives, in the default world, +0.41 / −0.02 / −0.13 for a net +0.26 change in the ratio. The evaluation channel dominates where harm becomes rare and changes sign at H₀ = 40%. — *App. D* — [fig](figures/F5_channels.png)
- **Synthetic validation cannot see curvature; a graded reference can teach it.** Every monitor's recall on held-out synthetic harm stays within 0.002 across κ. Deployment recall on surviving harm falls for the centroid (0.80 → 0.56 at κ = 0.25) and logistic (1.00 → 0.94) monitors. A *quadratic* monitor keeps ≥ 0.98, because the graded benign reference spans the curved side and is labelled exactly up to the boundary. Ladders (graded generator strengths along $p$) lose with κ (their own U 0 → 0.0099 at κ = 0.5); red-team patches (on-policy harmful outputs) lose much less (0 → 0.0023). — *Monte Carlo, 10⁶* — [fig](figures/F6_monitors.png)
- **No category switch.** With the symmetric rule the design point never jumps to the mirror branch, even at selectivity 36. Shrinkage across $p$ makes the distant branch too costly; the spec's drafting check had held that scale fixed. — *exact*

Scorecard: P2, P6 hold; P1 partial (5/6 Monte Carlo cells within 0.05 pp, the sixth finite-sample; κ = 0 reproduces 019's 13.0% but gives 16.1% vs 020's reported 17%); P3 (tangent-plane part), P4, P8, P9 fail as stated; P5, P7 hold in part. Stage C was not run.

## Takeaway for the phenomenon
The angle between a synthetic data set and real harm is not a fixed property of the generator once harm boundaries curve. Safety training moves the model's outputs, and the harm direction that matters is the one where they end up. For disjunctive harm categories this makes the blind spot larger, and the regime in which safety training raises undetected harm starts at lower base rates. For conjunctive ones it shrinks both. Validation on synthetic data reports none of this. Red-team (on-policy) evidence, and a flexible monitor trained against a broad graded benign set, are robust to it; evidence built from the generator's side of the boundary is not.

## Significance
It identifies a second, field-level rotation that adds to the distribution-level one ($\tan\varphi = r^2\tan\theta$), with a sign set by the logical structure of the harm. It also gives a falsifiable real-model prediction: disjunctive categories should show larger gaps between synthetic-validation recall and red-team recall. And it adds an argument for grading the benign reference (019): a flexible monitor can learn the boundary's shape from it.

## Novelty
The design point and Breitung's formula are standard in structural reliability (Hasofer & Lind 1974; Breitung 1984; from memory, to check). Using them to track how the relevant harm direction moves under safety training, and the regime-dependent sign of curvature's effect on undetected harm, appear new within the project. Confidence that they are new outside it: low–moderate.

## Publishability
A robustness section with one new mechanism (F1/F2) and one practical figure (F6). Not standalone: the bulk regime lacks theory and the monitors were trained in the plane.

## Assumptions
- One-sided curvature — convenience; it isolates the evaluation channel. The two-sided arm gives the same directions with larger baseline effects.
- In-plane curvature only — convenience (off-plane is 020's cone).
- Linear actor under a quadratic penalty — load-bearing: curvature cannot steer the actor, only change evaluation, evidence and calibration.
- |κ| ≤ 0.5 in output-scale units (at most a 27° turn of the boundary over one output standard deviation) — sets the effect size. The rotation scales with τ cot θ, so it is largest for good generators and low base rates.
- Monitors trained in the plane on 2·10⁵ samples — overstates logistic and quadratic monitors relative to 100-dimensional finite data.

## Changes to model spec
v1 gains an optional curved harm rule (1) (one- or two-sided, applied to grader and truth). κ = 0 is v1. Earlier conclusions stand for κ = 0.

## Code changes
New standalone `src/actmon_ext/curved.py`: calibration, graded truncated-normal moments, exact 1-D quadrature for H, U and the threshold, design point, tangent-plane U, Breitung H, and an end-to-end Monte Carlo. Study scripts: `common.py`, `predict051.py` (Stage A), `stageB.py`, `diag_regimes.py`, `diag_amplification.py`, `switch_cartoon.py`, `score.py`, `figs.py`, `build_notebook.py`. To merge into `actmon`: port `curved.py`, reusing 019's `controls` for the κ = 0 path, and re-check 020's 17%.

## Caveats & open issues
- The H₀ = 40% reversal is described, not derived.
- κ = 0 differs from 020's reported harm-left value by 0.2 pp (absolute); 019's U is reproduced exactly.
- Ratios with $U(0)$ near zero (κ ≤ −0.25 at low H₀) are unstable and were excluded from the sign tests.

## Next steps
- Theory: an expansion of U in κ around the half-space that makes the calibration term explicit, to explain the bulk regime; a second-order correction for the joint event (harmful and not flagged).
- Simulation: 100-dimensional finite-sample monitors, to test whether the graded reference still teaches curvature; Stage C (a safety penalty built from the harm field).
- Toward real experiments: for categories with known conjunctive vs disjunctive definitions, compare a probe's recall on red-team outputs of a safety-trained model with its synthetic-validation recall. Prediction: the gap is larger for disjunctive categories.
