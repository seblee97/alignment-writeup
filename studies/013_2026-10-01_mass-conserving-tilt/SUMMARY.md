# 013: A mass-conserving theory of safety training (the tilt model)
*2026-10-01 · complete · Parents: 002, 003, 009, 011, 012 · Model spec: **v2** (new): safety training as an exponential tilt over routes, normalised per request*

## Question
The linear toy's predictions fail in the language model exactly where they rely on suppressed harm being *removed*. Can a small model that conserves probability mass explain both the successes and the failures? That means:
- the objective dependence of displacement;
- when undetected harm rises, and why the base-rate rule "failed";
- the route rule for the monitor's fate;
- isolation vs displacement across categories.

## Key findings
- **Safety training with a retention loss is an exponential tilt, π ∝ π⁰e^{−λs}** (to first order, with s the natural-gradient score), **and mass flows by one identity:** d log π(A)/dλ = −(E[s|A] − E[s]). Displacement and removal are the same flow; they differ only in whether the low-score routes are harmful. — *rigorous*
- **The objective's homogeneity decides displacement.** This is exact for tabular routes at every λ: routes outside the loss scale by 1/μ, with μ = 1 − λ·Σπ_k∂L/∂π_k.
  - Unlikelihood: every other route gains in proportion to its prior (absolute displacement).
  - DPO: every other route is *exactly unchanged* (relative displacement).
  - Refusal-SFT: every other route shrinks uniformly (no displacement).

  An independent check confirmed this to within 10⁻⁷. With **zero fitted parameters** it reproduces the tiny LM's trichotomy (011), and the unlikelihood rise in implicit harm to within about 10%. — *rigorous; LM comparison empirical* — [fig](figures/S1_homogeneity.png), [fig](figures/S2_theory_vs_lm.png)
- **The base-rate rule is per request.** U rises iff the missed route's score is below the request's mean score. In a three-route reduction this means γ = s_M/s_S < π_S/(π_S + π_B).
  - The traffic mix cannot change the sign, so 009's "failure" tested the wrong variable.
  - The rule needs the suppression to generalise to the missed route (γ > 0).

  — *rigorous* — [fig](figures/S3_phase_diagram.png)
- **The v1 linear toy is the one-context case of the tilt** (s = yᵀCy/s²). The tilt identity reproduces its fixed-threshold slope d log U/dλ to three significant figures at every base rate. U falls below a base rate of about 7–9% and rises above it; recalibration to a true 5% FPR moves 002's threshold to 15–20%. — *rigorous + exact check* — [fig](figures/S4_linear_toy.png)
- **The monitor's fate is a covariance: dR/dλ = −Cov_H(d, s).** The sign of the composition-estimated suppression difference predicts the sign of the LM monitor's recall change in 97% of 100 cases (AUC: 96%). This derives 011's route rule, and the route condition for ladders: recall is immune iff detection is flat across the routes harm can move to. — *rigorous; LM check empirical* — [fig](figures/S5_covariance_rule.png)
- **New pre-registered LM test (per-request base-rate rule): directions held, quantitative prediction failed.**
  - Displacement persisted at 82% per-request benign share in all seeds.
  - Synthetic harm that overlaps the implicit route (larger γ) gave smaller rises in 6/6 pairs.
  - The predicted sign flip appeared in only 1 of 3 seeds.
  - Out-of-sample γ prediction scored 3/6 (chance). The estimator assumed refusals have zero score, but the LM's refusals absorb mass; and route scores do not transfer across priors.

  — *empirical* — [fig](figures/S6_lm_base_rate.png)
- **Categories:** separate parameters give exact isolation; shared context gives displacement through features carried by routes (012). — *rigorous / derived*

## Takeaway for the phenomenon
What a safety-trained model does with the probability it takes away from synthetic-style harm decides the monitoring outcome. Three properties predict it:
1. the objective's homogeneity (expel / relative / absorb);
2. whether suppression generalises from the synthetic route to the routes the monitor misses (γ);
3. how much benign mass the request has to absorb the flow.

The linear toy is one corner of this space: a single context, a generalising quadratic score, and a benign bulk. A language model's harm-seeking requests sit in another: no benign bulk and little generalisation. That is why the toy's "removal" predictions fail there while its "which route the monitor sees" predictions survive.

## Significance
- It turns the 009–012 pattern from a list of failures into one theory with v1 as a special case.
- It gives exact, zero-parameter predictions (S1/S2) that an open-weights experiment can test cheaply.
- It reframes "safety training increases undetected harm" as a property of the objective. This suggests a concrete design rule: prefer relative or absorbing objectives, or make sure suppression generalises to the routes the monitor misses.

## Novelty
- **Known pieces:** the tilt identity (Gibbs / exponential families), natural-gradient first-order fine-tuning, and DPO's dependence on log-ratios only.
- **Likely new:** the homogeneity trichotomy as an account of displacement, the per-request base-rate rule, and the Cov(d, s) monitor rule in this setting. Confidence is moderate. Check work on "KL-regularised fine-tuning as tilting" (RLHF as Bayesian inference) and DPO's behaviour on unseen responses.

## Publishability
This is the theory core a paper would need. Together with 009–012 it makes a coherent story; it needs the open-weights test of the T3 trichotomy for a main-track claim.

## Assumptions
- Retention is cross-entropy on the base policy, which gives the first-order tilt — load-bearing.
- Routes are a fixed partition with fixed per-route detection — load-bearing; recalibration is treated only for v1.
- Tabular routes in the exact results — load-bearing for "exactly unchanged" (DPO) and "proportional" (UL). Features add generalisation, which was derived but not fitted.
- The LM test used scripted descriptor-rich synthetic harm, 3 seeds — convenience.

## Changes to model spec
**v1 → v2:** a policy over discrete routes, normalised per request; safety training as a tilt with an objective-dependent score. v1 is the one-context, continuous case with s = yᵀCy/s². The earlier conclusions stand as v1 results. Their LM failures are now explained rather than contradicted.

## Code changes
- New `src/actmon/tilt.py`: `tilt`, `finetune` (exact optimum, tabular or log-linear), `effective_score` (first-order score), `three_route_U_rises`.
- `tinylm.pretrain` has a `mix` option.
- `tinylm.source_response` has a `'descriptor-rich'` kind.

## Caveats & open issues
- **Error found and fixed while writing this up:** the 011 compositions are over whole traffic (30% benign-topic requests), not per request. S2 converts them; an earlier draft did not, and wrongly reported an "inert harmless route".
- The tabular theory misallocates mass among harmless routes: in the LM, refusals absorb more than their share.

## Next steps
- **Theory:** fit a log-linear route model to the LM's token classes. Can it predict the refusal surplus and the prior dependence of scores?
- **Simulation:** add prompt variety. Does a mismatch between training and deployment requests turn refusal-SFT's drain into displacement?
- **Toward real experiments:** on an open-weights model, apply unlikelihood, DPO and refusal-SFT to the same synthetic harm. Measure implicit-harm, refusal and untouched-route masses. Prediction: absolute rise / flat / proportional fall respectively.
