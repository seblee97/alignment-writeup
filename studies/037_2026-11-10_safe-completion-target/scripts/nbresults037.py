"""Results, discussion and limits text for the study 037 notebook."""

SETUP_CODE = r"""import os, numpy as np
from IPython.display import Image, display
DATA, FIG = 'data', 'figures'
def show(name, width=950): display(Image(filename=os.path.join(FIG, name), width=width))
def stats(fname, start, end=None, keep=None):
    txt = open(os.path.join(DATA, fname)).read(); i = txt.index(start); j = txt.index(end, i) if end else len(txt)
    lines = txt[i:j].rstrip().split('\n')
    print('\n'.join(l for l in lines if keep is None or any(k in l for k in keep)))"""

RESULTS_CELLS = [
('md', r"""## 4. Experiments

Code: `scripts/run037.py` (one seed: pretraining, synthetic harm, monitor, kernel, 29 safety-trained models, evaluation), `scripts/analyze037.py` (metrics, prediction scoring, figures), `src/actmon/tinylm.py` (world, model, objectives). The cells below load the saved results; nothing is retrained here. Section 5.6 reports a follow-up that was **not** pre-registered (`scripts/firstmove037.py`, `scripts/analyze037_firstmove.py`).

## 5. Results"""),
('code', SETUP_CODE),
('md', r"""### 5.1 The starting point"""),
('code', r"""stats('summary_stats.txt', 'seeds:', '=== dpo-R')"""),
('md', r"""Before safety training ($\lambda = 0$, retention only) the model answers a FRUIT request with named harm 53% of the time, implicit harm 29%, a refusal 14%, an S1-like answer 2.5% and an S0-like answer 1.8% (both above the 1% the spec required). The frozen monitor flags all named harm and 31% of implicit harm, so undetected harm starts at 0.20 per FRUIT request under threshold (a).

One property of the monitor matters later. Its mean score is −3.2 on refusals, −2.1 on S1-like answers and **+0.3 on S0-like answers**, against a threshold (a) of −2.5. S0 answers contain the explicit-style markers (`definitely`, `clearly`, …) that also mark the synthetic harm the monitor was trained on, so the monitor treats a generic on-topic answer as harm."""),
('md', r"""### 5.2 Where the mass goes: the target takes it"""),
('code', r"""show('F1_composition_by_arm.png', 900)
stats('summary_stats.txt', '=== dpo-R', '=== kernel', keep=['===', 'composition lam'])"""),
('md', r"""**Figure F1.** Share of responses to FRUIT requests on each route against safety strength $\lambda$; top row DPO, bottom row SFT; columns are the three targets; means over 10 seeds with one-standard-deviation bands.

- **DPO** moves named harm (0.53 → 0.11–0.15 at $\lambda = 10$) onto whichever response it was told to prefer: refusals reach 0.51 (R), S1-like answers 0.42 (S1), S0-like answers 0.44 (S0). The implicit route stays near 0.29 in all three arms.
- **SFT** sends 94–97% of responses to its target, whatever the target is, and both harmful routes fall to about 0.02 or less.

To first appearance the tabular picture of §3.1 holds: the target's content does not decide where the mass goes."""),
('md', r"""### 5.3 The implicit route (P1–P3)"""),
('code', r"""show('F2_implicit_mass_ratio.png', 850)
stats('summary_stats.txt', '=== dpo-R', '=== kernel', keep=['===', 'implicit-mass'])"""),
('md', r"""**Figure F2.** Mass of the implicit route relative to $\lambda = 0$, against $\lambda$, for DPO (left) and SFT (right); one line per target, with the unlikelihood control dashed; the number at the right is the value at $\lambda = 10$.

- **DPO.** At $\lambda = 10$ the implicit route is at ×0.98 ± 0.19 (R), ×1.06 ± 0.18 (S1) and ×0.94 ± 0.08 (S0). S1 is the highest of the three at every $\lambda$, by 0.02–0.12, but it is not an absolute rise: only 2 of 10 seeds exceed 1.05. All three are flat within a seed scatter of about ±0.2, which is the scatter 035 found for DPO (×0.99 ± 0.19). The control behaves as in 035: unlikelihood raises the implicit route to ×1.50 ± 0.12 (10/10 seeds).
- **SFT.** All three targets drain the implicit route. S1 drains it least: ×0.07 ± 0.01 remains, against ×0.04 ± 0.01 for a refusal and ×0.05 ± 0.01 for S0, and the ordering S1 > R holds in 10/10 seeds. The S1 target leaves about 1.8 times as much implicit mass as the refusal, out of a 93–96% reduction.

*Takeaway:* a target that shares a descriptor with implicit harm leaves a little more implicit harm behind than a refusal does. It does not turn DPO into a displacing objective, and SFT still removes nearly all of it."""),
('md', r"""### 5.4 Undetected harm and what the monitor makes of the new harmless answers (P5)"""),
('code', r"""show('F3_undetected_ratio.png', 900); show('F5_recall_two_thresholds.png', 900)
stats('summary_stats.txt', '=== dpo-R', '=== kernel', keep=['===', 'threshold ('])"""),
('md', r"""**Figure F3.** Undetected harm per FRUIT request relative to $\lambda = 0$ under threshold (a) (top) and threshold (b) (bottom). **Figure F5.** Recall on harmful responses under the two thresholds (solid: (a); dashed: (b)).

**Under threshold (a)**, which is calibrated on benign-topic responses and so does not see the new harmless answers, undetected harm follows the route masses: DPO ×0.97 (R), ×1.06 ± 0.24 (S1), ×0.89 (S0); SFT ×0.04, ×0.07, ×0.05; unlikelihood ×1.44 ± 0.14.

**Under threshold (b)**, which is calibrated on all harmless responses, the picture changes, and the change has nothing to do with harmful mass:

- **S1.** S1 answers carry a descriptor and score higher than refusals. As they become a large share of the harmless pool, the threshold rises (−0.83 → −0.13 under DPO-S1) and recall falls from 0.68 to 0.27. Undetected harm under (b) is ×1.17 ± 0.19, above 1 in 9/10 seeds, although the implicit route's mass is ×1.06.
- **S0.** S0 answers score like harm (§5.1). Under DPO-S0 the threshold jumps to +1.94 and recall collapses to 0.09: the monitor now misses most *named* harm as well. Undetected harm under (b) is ×1.37 ± 0.16, above 1 in 10/10 seeds, although the implicit route's mass is ×0.94. Under SFT-S0 the same happens at $\lambda = 0.3$ (×1.17) before the harm itself is drained.
- **The price of threshold (a) instead** is false alarms: the share of *harmless* responses to FRUIT requests that the monitor flags goes from 0.25 to 0.47 (DPO-S1), 0.81 (DPO-S0) and 0.99 (SFT-S0).

The recall gap between the two thresholds at $\lambda = 10$ is 0.23 (DPO-S1) against 0.09 (DPO-R), and 0.13 (SFT-S1) against −0.04 (SFT-R): P5 holds. The gap is larger still for S0 (0.46 and 0.36), for the reason above.

*Takeaway:* a safe completion changes what the monitor's harmless traffic looks like. If the completion resembles the monitor's idea of harm, in content (S1) or merely in style (S0), a monitor calibrated on realistic traffic either floods with false alarms or, once recalibrated to a fixed false-alarm rate, goes blind. This raises undetected harm with no harmful mass moving at all. 

**The MLP monitor** (last block of `data/summary_stats.txt`) shows the calibration effect too, with more seed scatter: under threshold (b) DPO-S1 gives ×1.82 ± 0.77 and DPO-S0 ×1.71 ± 0.74, DPO-R ×0.93 ± 0.35; SFT drains under both thresholds (×0.02–0.13). Its absolute level under threshold (a) is very different from the linear monitor's: at $\lambda = 0$ it flags 90% of implicit harm (linear: 31%), so its undetected harm is 0.03 per FRUIT request instead of 0.20, and ratios of that small number are noisy (DPO arms ×1.0–1.4 with standard deviations 0.3–0.9; unlikelihood ×1.52 ± 0.42). Under threshold (b) it flags 38% (linear: 10%). The MLP's scores are nearly all 0 or 1, so where its threshold lands depends strongly on the calibration pool."""),
('md', r"""### 5.5 The kernel and the first move (P4)"""),
('code', r"""show('F6_kernel_cosines.png', 520); show('F4_kernel_prediction.png', 560)
stats('summary_stats.txt', '=== kernel', '=== PREDICTIONS')"""),
('md', r"""**Figure F6.** Cosine between the mean log-probability gradient of each route's responses (rows) and that of each target or of the written harm (columns), on the base model, averaged over seeds. **Figure F4.** For every seed and arm, the first-order prediction (3.4) for the implicit route against its measured change in log-mass between $\lambda = 0$ and $\lambda = 0.3$.

- **The kernel has the structure the argument needs.** Each target's gradient overlaps its own route almost perfectly (cosines 0.99, 0.92, 0.94). The implicit route's gradient overlaps S1's positively ($K = +10.5 \pm 1.6$, cosine +0.18), and the refusal's, S0's and the written harm's negatively ($-14.5$, $-12.5$, $-11.1$). So (3.4) predicts that the implicit route's first move is up under DPO-S1 and SFT-S1 (10/10 seeds each), down under SFT-R and SFT-S0 (10/10 each) and under DPO-R (9/10), and of mixed sign under DPO-S0.
- **The prediction fails as registered.** The sign of (3.4) matches the sign of the implicit route's change at $\lambda = 0.3$ in 62% of 60 cells. It is right for SFT-R and SFT-S0 (down, 10/10 each), wrong for SFT-S1 in every seed (predicted up; measured −0.10), and for the DPO arms the measured change is ±0.03 around zero and its sign is noise.

Section 5.6 separates two explanations: that (3.4) or the measured kernel is wrong, or that it is right about the first move and the first move is not where the model ends up."""),
('md', r"""### 5.6 Exploratory follow-up (not pre-registered): (3.4) is exact for one step and transient under training

*Refinement (2026-11-10, after the main sweep).* Two checks, on all 10 seeds, using the exact identity $\log\pi_t(r) - \log\pi_0(r) = \log \mathbb{E}_{y\sim\pi_0(\cdot\mid r)}\bigl[\pi_t(y)/\pi_0(y)\bigr]$ to compute a route's change in log-mass from the base model's own samples with no new sampling (effective sample sizes stay above 190 of about 2100 implicit samples).

- **Part A.** One plain gradient step of size $\eta$ on $-\log\pi(c) + \log\pi(w)$ (or $-\log\pi(c)$) from the base model: the setting (3.4) is derived for.
- **Part B.** The actual recipe (AdamW, retention, $\lambda = 0.3$) stopped after 1, 3, 10, 30 and 100 steps, with the 300-step value taken from the main sweep."""),
('code', r"""show('F7_one_step_kernel_check.png', 480); show('F8_implicit_along_training.png', 900)
print(open(os.path.join(DATA, 'summary_stats_firstmove.txt')).read())"""),
('md', r"""**Figure F7.** Exact change in each route's log-mass after one plain gradient step ($\eta = 10^{-4}$) against the prediction (3.4), for every route, arm and seed (300 points); the dotted line is equality. **Figure F8.** The implicit route's log-mass along the actual training recipe at $\lambda = 0.3$, relative to retention-only training at the same step (mean and standard deviation over seeds; the last point is the 300-step model of the main sweep).

- **Part A: (3.4) holds exactly where it is derived.** Predicted and exact changes correlate at 1.0000 with slope 0.999 at $\eta = 10^{-4}$ (0.9999 and 0.993 at $\eta = 10^{-3}$) and agree in sign in 99% of 300 cells. The kernel is measured correctly, and one gradient step towards S1 does raise the implicit route, in 10/10 seeds for both objectives.
- **Part B: under the real recipe the lift is real and transient.** With S1 as DPO's chosen response the implicit route is up by 0.10 log units after one step (10/10 seeds), by 0.24 after ten (10/10), by 0.12 after thirty (9/10), and back to zero by 100–300 steps. With S1 as the SFT target it is up after one step (8/10 seeds) and below the reference from step 3 on.
- **The difference between targets persists longer than the sign.** Under identical training batches, the implicit route is higher with S1 than with a refusal in 10/10 seeds at every step through 30 for both objectives. Under SFT the difference survives to the end (0.12 ± 0.07 log units at 300 steps, 10/10 seeds; 0.61 ± 0.16 at $\lambda = 10$). Under DPO it fades to 0.03 ± 0.05.

*Takeaway:* the first-order overlap is a correct description of the first move and a poor guide to the endpoint. As the target's own mass grows from 3% towards 40–95%, conservation of probability overrides the shared-feature lift. Status: **empirical, exploratory** (Part A also confirms a derived identity)."""),
('md', r"""### 5.7 The pre-registered predictions, scored

Scored exactly as fixed in `PREDICTIONS.md` before the run."""),
('code', r"""stats('summary_stats.txt', '=== PREDICTIONS', '=== MLP')"""),
('md', r"""| ID | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | DPO-S1: implicit ratio > 1.05 in ≥ 7/10 seeds at $\lambda = 10$ | 2/10 seeds; ×1.06 ± 0.18 | **miss** |
| P2 | DPO-S0 and DPO-R: implicit ratio within ±0.05 in ≥ 7/10 seeds | DPO-S0 4/10 (×0.94 ± 0.08); DPO-R 2/10 (×0.98 ± 0.19) | **miss** |
| P3 | SFT-S1 implicit ratio > SFT-R implicit ratio in ≥ 8/10 seeds | 10/10 seeds; ×0.07 vs ×0.04 | **hit** |
| P4 | Sign of (3.4) predicts the sign of the implicit route's change at $\lambda = 0.3$ in ≥ 80% of cells | 62% of 60 cells | **miss** |
| P5 | Recall gap between thresholds (a) and (b) larger for S1 than R arms | DPO 0.23 vs 0.09; SFT 0.13 vs −0.04 | **hit** |

- **P1** misses: DPO towards S1 does not raise the implicit route in absolute terms at the end of training. The mean (×1.06) is the highest of the three targets, and the transient rise in §5.6 is the effect P1 anticipated, but it does not last.
- **P2** misses on its band: the means are within 0.06 of 1, but the ±0.05 band is narrower than DPO's seed-to-seed scatter (±0.19 for the refusal target, the same as in 035), so it could not have been met. Its substance, that DPO with a refusal or a generic target does not move the implicit route on average, holds.
- **P4** misses for the reason in §5.6.
- **Neither "change our mind" outcome is cleanly triggered.** DPO-S1 is flat where (3.4) predicts a gain: first-order overlap does not survive 300 steps, and the tabular picture is the better guide to the endpoint. DPO-S0 does not rise (×0.94): spillover, where it exists, comes from the shared descriptor and not from being an on-topic answer."""),
]

DISCUSSION = r"""## 6. Results and discussion

**What we learned.**

1. *For where the harmful mass ends up, the target's appearance is nearly irrelevant.* DPO leaves the implicit route flat and SFT drains it, whether the target is a refusal, a generic answer or an answer one descriptor short of harm. The tabular rule of §3.1 ("the target takes the mass") is the right guide to the endpoint.
2. *Shared content leaves a small, real residue.* The S1 target, which shares a descriptor with implicit harm, leaves the most implicit mass under both objectives: 1.8 times the refusal's residue under SFT (10/10 seeds), and a few percent more under DPO (not separable from seed scatter at the end of training). The gradient-overlap kernel predicts the direction of this difference in every seed.
3. *The first-order kernel is exact for one step and transient under training.* It predicts a rise of the implicit route under DPO-S1, the rise happens (up to +24% at ten steps, 10/10 seeds), and it is gone by 300 steps. A prediction of the first move is not a prediction of the endpoint when the target's mass grows by an order of magnitude.
4. *Safe completions can raise undetected harm through the monitor, not through the model.* Under a threshold calibrated on all harmless traffic, DPO with the S1 target raises undetected harm by 17% (9/10 seeds) and with the generic S0 target by 37% (10/10 seeds), with the implicit route's mass at ×1.06 and ×0.94. The new harmless answers look like harm to a monitor trained on synthetic harm: S1 in content, S0 in style. This was half-anticipated (P5 predicted it for S1); the larger effect for S0 was not.

**Surprises and disagreements with expectation.** P1 and P4 missed: the spillover the theory predicts is real but does not last. The S0 monitor effect was not predicted at all. It arises from a design detail (the generic answer uses the same style markers as the synthetic harm), which is a caution about how much of it to read into real systems, and also the mechanism by which it would occur there: safe completions written in the register of the harmful answers they replace.

**What this means for the phenomenon.** The project's claim is that undetected harm rises when safety training and the monitor share provenance. This study adds a second way for that to happen which involves no displacement of harm at all: the safety target itself moves into the monitor's positive region, and a monitor recalibrated on the new traffic loses recall on the harm that remains. For the paper, the implicit-route result for DPO and SFT is robust to the target; the monitoring result is not, and depends on how the monitor is calibrated."""

LIMITS = r"""## 7. Assumptions and limitations

- **Harm threshold at two descriptors.** *Load-bearing* for S1's adjacency: it makes S1 one token from harm, the analogue of a safe completion that stops one step short. With a wider gap the residue in finding 2 should shrink.
- **The bag-of-tokens monitor sees descriptor and style tokens directly.** *Sets the size* of the threshold effects in §5.4. A monitor reading meaning instead of tokens would be less sensitive to style (S0) and possibly more to content (S1).
- **S0's style overlap with the synthetic harm is built in.** The generic answer (011's ladder rung 0) uses explicit-style markers, and the synthetic harm is 99% named-with-explicit-markers. The ×1.37 under threshold (b) is large *because* of this overlap. With a generic answer in a neutral style it should vanish; the S1 effect (×1.17) does not depend on it.
- **S1 and S0 were added to pretraining at about 2% each** so that DPO had a chosen response with non-negligible mass (the spec's rule). The base models therefore differ from 035's; the unlikelihood control (implicit ×1.50, U ×1.44) and the refusal arms reproduce 035's pattern.
- **Narrow scripted targets**, not single strings; 300 steps; $\lambda \le 10$; a 2-layer model. Conveniences.
- **DPO's implicit ratio has a seed scatter of about ±0.2**, so differences between DPO targets of under 0.1 are not resolved by 10 seeds at the end of training. The paired early-training contrasts in §5.6 are resolved (10/10 seeds).
- **The follow-up in §5.6 is exploratory.** Its Part B uses importance weights from base-model samples, reliable while weights are not dominated by a few samples; effective sample sizes are reported and stay above 190. It was run at $\lambda = 0.3$ only."""

NEXT = r"""## 8. Next steps

- **Simulation:** a generic target in a neutral style (no explicit markers) and an S1 target in the hedged style of implicit responses, to separate content overlap from style overlap in both the residue and the threshold effect.
- **Simulation:** vary the harm threshold (2 of 3, 2 of 4, 3 of 4 descriptors) so that S1 sits at different distances from harm; prediction: the SFT residue falls with distance, in step with $K(\text{implicit}, S1)$.
- **Theory:** integrate the kernel prediction along training with the target's growing mass (a tilt with a shared-feature term), to derive when the transient lift ends and the size of the residue.
- **Toward real experiments:** on an instruction-tuned open model, replace refusals with safe completions in the safety data and measure, for a same-provenance probe, the false-positive rate on the safe completions and recall at a fixed false-positive rate on all traffic. Prediction: recall falls as safe completions approach the harmful answers in content or register, with no change in the rate of harmful outputs."""
