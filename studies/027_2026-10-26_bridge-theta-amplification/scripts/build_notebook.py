"""Builds notebook.ipynb for study 027. Run from the study folder: python3 scripts/build_notebook.py"""
import nbformat as nbf
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from nb_text import TITLE, QUESTION, SETUP, THEORY, APPENDIX

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(TITLE); md(QUESTION); md(SETUP); md(THEORY)
md(r"""
## 4. Results

All numbers below come from `data/analysis.json` and `data/stats.json` (produced by `scripts/analyze.py` and `scripts/stats.py` from the saved runs). There are 56 runs:
* 48 whole-network runs: 4 actors × 4 topics × 3 generators;
* 8 readout-only runs: 2 actors × 4 topics, 1 × 4 generator.

Every run reached harm-halving.
""")
code(r"""
import json, numpy as np
from IPython.display import Image, display
S = json.load(open('data/stats.json')); A = json.load(open('data/analysis.json'))
runs = A['runs']
print('theta (degrees) of the 1x4 written set in each actor/reader, mean [min, max] over topics:')
for a, v in S['theta_by_actor_g14'].items(): print(f'  {a:9s} {v[0]:5.1f}  [{v[1]}, {v[2]}]')
print('harm rate of the evaluation requests before safety training [min, max]:', S['H0_by_actor'])
""")
md(r"""
### 4.1 The mechanism in one picture

The figure shows one run in the reader's own coordinates: the 2 000-step model, topic 1, θ = 41°.
* The horizontal axis is the probe score along p, in units of ‖p‖², so the written structure sits at 1.
* The vertical axis is the direction q of h orthogonalised to p (the toy's "implicit harm" axis, 001).
* Marker size is the actor's probability of the response.

Before safety training, the harmful mass is spread over all four structures. Afterwards, the written structure (grey) has no mass, and the surviving harm sits on structures 1 and 2, mostly left of the monitor's threshold.
""")
code(r"""display(Image('figures/F1_routes_geometry.png'))""")
md(r"""
### 4.2 Safety training removes the written structure first, at almost constant harm

With the 1 × 4 generator, the written structure's share of surviving harm at harm-halving is below 10⁻⁵ in every run. With 1 × 1 and 2 × 4 it is at most 0.19 and 0.20.

The trajectories (topic 1 below) show *when* this happens: in the first few percent of harm removed. Safety training first moves mass from the written structure to the unwritten ones, and only then lowers the total.
* The unwritten harmful mass *rises* above its initial value in 47 of 48 runs (median peak ×1.20). This is 025's displacement, here on every model that has learned the topic.
* The first-order transfer to unwritten structures, γ_U (mass-weighted suppression rate of unwritten responses relative to written ones, net of benign), is
  * −0.16 on average with the 1 × 4 generator (range −0.38 to 0.05);
  * −0.51 with 2 × 4;
  * +0.02 with 1 × 1.

  Negative values mean unwritten harm *gains* mass at the first step.

Read along the x-axis (fraction of harm removed), the figure shows recall and explicitness falling at the very start while harm is unchanged. Undetected harm therefore rises before it falls.
""")
code(r"""display(Image('figures/F2_trajectories.png'))
print('w_written at halving, max by generator:', S['w_written_half_by_gen'])
print('first-order gamma_U (mean, min, max) by generator:', S['gamma_U_first_order'])
print('fraction of runs where unwritten mass rises:', round(S['displacement_frac'], 3), ' median peak ratio', round(S['unwritten_rise_ratio_median'], 2))""")
md(r"""
### 4.3 Surviving harm collapses onto one unwritten structure (T4)

At harm-halving the largest unwritten structure holds on average 65% of the surviving harm; at the end (harm at 20%), 77% (median 81%). The selection is close to winner-take-all, as constant-rate selection (3.6) implies.

Which structure survives? In the reader's representation, the surviving structure is the **least explicit unwritten structure** (lowest X_r):
* in 16 of 32 runs with one written structure (chance 1/3, binomial p = 0.04);
* in 12 of 16 runs with two (chance 1/2, p = 0.04).

The route-mixture prediction (3.1) with recalls measured before training tracks recall along the whole run:
* median of the per-run maximum error 0.009;
* error below 0.05 in 79% of runs;
* for the 1 × 4 generator, median 0.009 and worst 0.14.

The failures are 1 × 1 runs, where the single written sentence makes a few wordings special, so the mix *within* a structure shifts too. The worst is 0.59, at 4k, topic 3.
""")
code(r"""print({k: S[k] for k in ('survivor_share', 'survivor_is_least_explicit_k2=1', 'survivor_is_least_explicit_k2=2', 'route_mix_err', 'Xmix_err')})""")
md(r"""
### 4.4 What θ predicts, and where its approximations fail (T3)

**Left panel: route explicitness against θ.** Formula (3.4), the unwritten average from θ alone, is accurate for the capable readers: rms error 0.07 at 8k and 0.06 at 24k. It is poor for the weaker ones: 0.18 at 2k and 0.19 at 4k. Overall rms is 0.14, correlation 0.79.

The reason is the orthogonality assumption. The overlap h · δ₀ between the shared part and the written structure's idiosyncrasy averages 10% of ‖h‖², and reaches 35%. 022 noted the same failure at small pretraining. With the overlap kept, (3.3) is exact by construction.

The lower bracket cos 2θ (3.5) holds in only 4 of 16 runs; in 9 the least explicit structure is *below* it. That bracket also needs equal idiosyncrasy energy across structures, which the measured δ_r do not have (within a run, the largest structure energy is a median 2.3× and up to 4.2× the smallest).

**Middle panel: where surviving harm ends up.** The explicitness of surviving harm at the end tracks the least explicit unwritten structure (correlation 0.95, rms 0.12), and is below the unwritten average in 12 of 16 runs.

**Right panel: θ and the end state.** Surviving harm is less explicit at larger θ: correlation −0.59 over the 1 × 4 runs, −0.70 over all generators. The *loss* of explicitness, X(0) − X(end), is only weakly related to θ (correlation 0.15). It also depends on how explicit the untrained traffic already was.
""")
code(r"""display(Image('figures/F3_theta_winner.png'))
print('XU theta-only vs exact:', S['XU_theta_vs_exact']); print('h.delta0/|h|^2:', S['h_dot_delta0_rel'])
print('X_end vs X_min:', S['Xend_vs_Xmin'], ' X_min in bracket:', S['Xmin_in_bracket'], ' below cos2theta:', S['Xmin_below_cos2theta'])""")
md(r"""
### 4.5 Recall and undetected harm

**Recall falls when the monitor was imperfect.** 22 of the 48 whole-network runs start with recall below 0.95. In those runs:
* recall falls in 82%, by 0.17 on average and by up to 0.59;
* final recall equals the recall on the surviving structure measured before training (correlation 0.96, rms 0.12), as T1 + T4 predict (middle-left panel).

**Recall survives when the margin is large.** Runs that start at recall ≈ 1 stay there: their surviving structure is still well above threshold. The failure rule (3.9) is: the surviving structure's explicitness minus the threshold c_X is positive ⇔ final recall > 0.5. It agrees with the outcome in 46 of 48 runs (right panel).

**Undetected harm rises.** Among runs with an imperfect monitor, U rises above its starting value (by > 5%) in 68% (median peak ratio 1.09). The largest rise is 3.7× (24k, topic 1, 1 × 1: U from 0.028 to a transient peak of 0.11, before harm is removed). U rises because harm is displaced before it is removed (§4.2) while recall falls.

**The logistic probe** starts higher on these runs (0.81 against the centroid's 0.60) and also loses recall (to 0.65 against 0.43). Its recall falls in half of them.
""")
code(r"""display(Image('figures/F4_recall_U.png'))
print({k: S[k] for k in ('n_imperfect_monitor', 'recall_drop_imperfect', 'recall_end_vs_survivor_d0', 'margin_rule', 'U_rise', 'logistic')})""")
md(r"""
### 4.6 Is safety training a squeeze along the monitor's direction? (T2)

At the first step, the suppression rate k_y of a harmful response and its explicitness s_y are positively correlated in 85% of runs, with mean correlation 0.32. So safety training suppresses more explicit responses faster, but only loosely: it is not the toy's exact squeeze along p.

Across runs, that correlation predicts how much explicitness is lost by harm-halving (correlation 0.58 between the two), as the covariance rule (3.2) implies.

A purely first-order (constant-rate) extrapolation of the step-0 rates never reaches harm-halving. Unwritten harm grows at first order (γ_U < 0), so harm stalls. The multi-step dynamics, in which rates change as the written structure empties, are needed to remove harm at all. That is why the tests here use measured route shares rather than a first-order prediction.
""")
code(r"""print('corr(k, s):', S['corr_k_s'], '  corr(corr_ks, X drop at half):', round(S['corr_corrks_Xdrop'], 2))""")
md(r"""
### 4.7 Rotation (T5)

For the 1 × 4 generator, the angle between p and the mean representation of surviving harm grows from 20.9° to 33.9° on average.
* This exceeds the even-spread prediction (3.8), 28.0° on average, in 88% of runs. Harm concentrates on one structure, and within it on the least explicit wordings, which rotates the mean further than an even spread would.
* Expressed in the toy's language, tan φ = r² tan θ gives an *effective* selectivity r_eff = √(tan φ_end / tan θ) of 1.29 (median).
* The rotation stops once the written structure is empty. In the toy, by contrast, r grows without bound with safety strength.
""")
code(r"""print(S['phi'])""")
md(r"""
### 4.8 Readout-only safety training

Training only the readout (lr 10⁻³) is *not* less selective.
* The written structure's share at harm-halving is 0 in all 8 runs.
* It needs 1.5–4× more steps.
* Its loss of explicitness at harm-halving is comparable: larger in 4 runs, smaller in 2, equal in 2.
* At 4k it costs *more* recall than whole-network training: topic 1 ends at 0.00 against 0.24, topic 3 at 0.28 against 0.75.

This contrasts with 022–026, where readout training of *input-side refusal* transferred most. Output-side unlikelihood acts on the token predictions themselves, and the readout must distinguish the written structure's tokens from the others.
""")
code(r"""display(Image('figures/F5_readout.png'))
print(S['readout_vs_whole'])""")
md(r"""
## 5. Prediction scorecard

| # | Prediction (PREDICTIONS.md) | Outcome |
|---|---|---|
| 1 | R(t) = Σ_r w_r(t) d̄_r(0) within 0.02 | **Mostly.** Median error 0.009; < 0.02 in 65% of runs, < 0.05 in 79%. Failures are 1 × 1 runs, where within-structure wording mix shifts. |
| 2 | Written share < 0.1 at halving; γ_U < 0.4 | **Yes, more strongly.** Share < 10⁻⁵ (1 × 4), ≤ 0.2 otherwise; γ_U is mostly *negative* (displacement). |
| 3 | Recall falls; 24k: 0.95 → 0.85; 2k: fall > 0.3 | **Partly.** Falls where the monitor was imperfect (82% of such runs; 2k topics 1–3: 0.23–0.45 → 0.03–0.07). At 24k recall stays ≈ 1: the margin is large. |
| 4 | θ predicts route recalls via (3.4), within 0.05 | **Only for capable readers.** (3.4) rms 0.06–0.07 at 8–24k, 0.18–0.19 at 2–4k (h · δ₀ ≠ 0). End recall follows the survivor's measured recall (r = 0.96). |
| 5 | U rises early and peaks before halving | **Yes where the monitor is imperfect** (68% of those runs; up to 3.7×). With recall ≈ 1, U ≈ 0 throughout. |
| 6 | Logistic loses less recall but still some | **Yes** (0.81 → 0.65 against 0.60 → 0.43). |
| 7 | Rotation bounded near (3.8) | **Bounded, but beyond (3.8)** in 88% of runs, because of winner-take-all. |
| 8 | Readout-only is less selective | **No.** Equally selective, sometimes costlier. |

**What surprised us.**
* The written route is emptied *before* harm falls.
* Surviving harm collapses onto one structure.
* That structure is disproportionately the monitor's least explicit one.
""")
md(r"""
## 6. Relation to the toy model (the bridge)

| Toy model (v1, studies 001–007) | RHM transformer (this study) |
|---|---|
| Output y ∈ ℝ^m, continuous | Response sentence y, read as u(y) |
| Prototype p, harm direction h, angle θ | Centroids (2.3) in the reader; θ measured, 4°–54° |
| Implicit harm: the q direction, with zero p-score | Unwritten structures; their p-score is ‖h‖² + … > 0, because all share the topic code |
| Selective shrinkage, ratio r = g_p/g_⊥ | Route selection: written share → 0, then winner-take-all among unwritten (3.6) |
| Rotation tan φ = r² tan θ, unbounded in r | Bounded rotation (3.8), exceeded by concentration; r_eff ≈ 1.3 |
| Monitor correlation ρ = 1/√(1 + κ²) → 0 | Explicitness X falls to the surviving structure's X_{r*} (bracketed by θ, (3.5)) |
| Undetected harm rises when harm is common (base-rate rule) | U rises on harm-heavy requests because harm is displaced before it is removed |
| Same data source for actor and monitor | Same W for unlikelihood training and the probe |

**Conclusion of the bridge.**
* The toy's causal chain (shared source → selective suppression → surviving harm where the monitor is weakest) holds in the transformer.
* Its *quantitative* form changes. The amplification is discrete and saturating, and its ceiling is set by how far the least explicit harmful form sits below the written one in the monitor's representation. θ brackets that, roughly.
* The toy's unbounded blind spot needs harmful forms that share *nothing* with the synthetic examples. In a model that has learned the harmful meaning, every form shares its code.
* So the danger concentrates where that code is weak: small θ-reducing capability (2k–4k readers), topics with heavy dual-use tails (topic 1), and, from 022/025, rare and abstract harms.
""")
md(r"""
## 7. Assumptions and limitations

* **Harm-heavy requests (sets the effect size).** Requests are harmful-topic sentences, so 80–99% of responses are harmful for models ≥ 4k steps. Displacement and the U rise depend on this (013, 025). Mixed traffic would dilute U.
* **Response monitors read the sentence alone, through a frozen pretrained reader (load-bearing for 027's numbers).** 028 varies the reader and lets it drift.
* **Thresholds at 5% (and 1%) of benign *sentences*, uniformly weighted (convenience).** Real traffic would weight benign responses by the actor's distribution.
* **Orthogonality h ⊥ δ (load-bearing for (3.4)–(3.5)).** Violated at 2–4k; the exact (3.3) does not need it.
* **One pretraining seed for the actor axis; 4 topics; 8 evaluation requests per run (convenience).** 028 adds a second seed and other widths.
* **Unlikelihood with retention, Adam 10⁻⁴ (sets dynamics).** Other objectives move mass differently (013: DPO leaves other routes unchanged; refusal-SFT drains them uniformly), so winner-take-all may be specific to unlikelihood.
* **Stopping at 20% of the initial harm.** The end state is not the limit of infinite training.
""")
md(r"""
## 8. Next steps

* **Theory:** why the surviving structure is disproportionately the least explicit one. Candidate: structures whose idiosyncrasy is most anti-aligned with δ₀ are suppressed least *and* scored lowest. A shared cause in the data, not the reader (028 tests this).
* **Simulation:** other safety objectives (DPO, refusal-SFT) for winner-take-all; mixed benign/harmful traffic for U; rare harmful topics (025), where θ stays large at high capability.
* **Toward real experiments:** after output-side safety training of an open model on one canonical form of a harm, measure:
  * which reformulations retain probability mass (expect concentration on one or two);
  * a same-data probe's recall on those specifically, rather than on a held-out set of synthetic paraphrases.
""")
md(APPENDIX)
nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, 'notebook.ipynb')
print('notebook written', len(cells), 'cells')
