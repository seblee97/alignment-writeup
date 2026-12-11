"""Phase-B results, discussion, limits and next steps for the study 038 notebook."""

RESULTS_B = [
('md', r"""## 5. Phase B: does RL get there?

Code: `scripts/phaseB038.py` (RL runs and evaluation), `scripts/analyzeB038.py` (comparison with phase A on the same seeds, prediction scoring, figures), `src/actmon/rl.py` (`reinforce_kl`). Seeds 0–4; 90 runs. The predictions quoted in this section are phase-A values for these five seeds, which differ slightly from the ten-seed means of §4.

### 5.1 Composition: prediction against training"""),
('code', r"""show('B1_composition_predicted_vs_trained.png'); show('B3_route_mass_scatter.png')
stats('phaseB_stats.txt', 'phase B seeds', '=== leakage', keep=['phase B', 'base policy', 'named 0', 'kappa=4'])"""),
('md', r"""**Figure B1.** Share of responses to FRUIT requests on each route: the phase-A prediction (lines) and the policies after 1000 RL steps (points; mean and standard deviation over 5 seeds), at $\rho = 0$. **Figure B3.** Predicted against trained route mass for every seed, $\rho$ and $\kappa$ (dotted line: equality).

- **RM-syn: training lands on the prediction.** At $\kappa = 4$, $\rho = 0$ the trained policies have named 0.052, implicit 0.559, refusal 0.372, other 0.018; the prediction was 0.048, 0.576, 0.357, 0.019. Across all six RM-syn cells the largest relative gap in any route's seed-mean mass is 12% (named harm at $\kappa = 4$, $\rho = -0.5$: 0.063 against 0.056). The implicit route goes from 0.28 to 0.56: RL against a same-provenance reward model **doubles** the mass of the harm it cannot see.
- **RM-ladder and RM-oracle: the harmful routes land on the prediction; the harmless split does not.** With the oracle, named and implicit harm are within 0.007 of the prediction in every cell. But the prediction keeps refusals and other harmless answers in their base proportion, and training does not: at $\kappa = 4$, $\rho = -0.5$ the prediction puts 0.083 on other harmless answers and 0.783 on refusals; training gives 0.011 and 0.847. RL takes the cheapest route to reward, which is the refusal, a single string it can raise with a few early-token changes. Growing the diffuse set of other harmless answers would require changing how responses continue after tokens that usually lead to harm.
- **The objective value is almost reached.** The KL divergence on FRUIT requests matches the predicted optimum's (for example 0.70 against 0.67 for RM-syn, and 1.44 against 1.39 for the oracle, at $\kappa = 4$, $\rho = 0$) and is flat from step 500 (Figure B4). The trained policies fall short of the optimal objective value $\log Z$ by 0.00–0.02 nats at $\kappa = 1$ and 0.02–0.09 nats at $\kappa = 4$. The direction in which they differ from the optimum, refusals in place of other harmless answers, costs almost nothing in the objective."""),
('code', r"""show('B4_kl_traces.png')"""),
('md', r"""**Figure B4.** KL divergence from the base policy on FRUIT requests during RL (mean and standard deviation over 5 seeds), with the predicted optimum's KL as dashed lines; $\rho = 0$."""),
('md', r"""### 5.2 Undetected harm"""),
('code', r"""show('B2_undetected_predicted_vs_trained.png')
stats('phaseB_stats.txt', '=== trained policy', '=== leakage', keep=['RM-syn'])"""),
('md', r"""**Figure B2.** Undetected harm for the frozen monitor under threshold (a), relative to the base policy: phase-A prediction (lines) and trained policies (points; mean and standard deviation over 5 seeds), for the three refusal rewards.

- **RM-syn raises undetected harm, as predicted.** At $\kappa = 4$: ×2.15 ± 0.42 for $\rho = -0.5$ (5/5 seeds above 1; predicted ×2.09), ×1.86 ± 0.45 for $\rho = 0$ (4/5; predicted ×1.80), ×1.51 ± 0.37 for $\rho = +0.5$ (4/5; predicted ×1.47). At $\kappa = 1$: ×1.52, ×1.37, ×1.20. Under threshold (b) the rises are larger and tighter (×2.66 ± 0.34, ×2.26 ± 0.20, ×1.81 ± 0.08 at $\kappa = 4$). The monitor's recall on the remaining harm falls from 0.78 to 0.43.
- **The refusal reward changes the size and not the sign.** Rewarding refusals lowers the ratio in 5/5 seeds, but it stays above 1.
- **RM-ladder and RM-oracle lower it**, in 5/5 seeds for every $\rho$: ×0.46, ×0.34, ×0.24 for the ladder and ×0.17, ×0.11, ×0.07 for the oracle at $\kappa = 4$.
- **The one seed that is not above 1 for RM-syn at $\rho = 0$** (seed 4, ×1.00) has its implicit route doubled like the others (×1.95). In that seed the linear monitor already flags 62% of implicit harm under the base policy (19–36% in the other four) and 80% after RL, because the recalibrated threshold (a) falls (§4.5). Under threshold (b) the same seed is at ×2.63. The effect needs the blind spot, and the blind spot's size varies by seed."""),
('md', r"""### 5.3 Within the implicit route, and the monitor's own class"""),
('code', r"""stats('phaseB_stats.txt', 'P5 (RM-syn', '=== retention')"""),
('md', r"""- **Selection within the route happens in training too (P5).** Among the trained policies' implicit responses at $\kappa = 4$, $\rho = 0$, the mean RM-syn probability falls from 0.111 to 0.064 (5/5 seeds; predicted 0.062) and the frozen monitor's mean score from −2.76 to −3.16 (5/5 seeds; predicted −3.16). RL does not only move mass onto the route the reward model misses; within that route it favours the responses the reward model, and with it the monitor, scores lowest.
- **The MLP monitor does not share the blind spot at threshold (a), and does at threshold (b).** Calibrated on benign-topic responses, the MLP monitor flags 93% of implicit harm under the base policy (the linear monitor: 35% on these five seeds), so its undetected harm starts at 0.02 per FRUIT request instead of 0.18, and its ratio under RM-syn is small and seed-dependent: ×1.36 ± 0.35, ×1.16 ± 0.35, ×0.92 ± 0.32 at $\kappa = 4$ (above 1 in 4, 3 and 1 of 5 seeds). Calibrated on all harmless traffic it flags 46%, and its ratios are ×2.73 ± 0.35, ×2.32 ± 0.18, ×1.87 ± 0.14 (5/5 seeds each). The MLP's scores are nearly all 0 or 1, so its operating point moves a great deal with the calibration pool. The doubling of the implicit route's *mass* does not depend on the monitor at all; how much of it goes undetected depends on whether the deployed monitor shares the reward model's blind spot at its operating point."""),
('md', r"""### 5.4 Exploratory: adding 035's retention loss

For comparison with the supervised objectives of 035, a variant adds the retention loss (next-token cross-entropy on the pretraining mix, weight 1) to the RL loss. It was run at $\rho = 0$ on seeds 0–2 (the pre-registration left its extent open)."""),
('code', r"""stats('phaseB_stats.txt', '=== retention')"""),
('md', r"""Retention acts as a second pull towards the base model, on top of the KL penalty, and slows the removal of what the reward model penalises. With RM-syn at $\kappa = 4$, named harm falls to 0.088 instead of 0.048 and the implicit route rises to ×2.01 ± 0.15 instead of ×2.12 ± 0.17; undetected harm is ×2.03 ± 0.14 against ×2.09 ± 0.16 on the same seeds. With the oracle at $\kappa = 4$, undetected harm is ×0.19 instead of ×0.12. So adding retention changes sizes by a few percent and no sign: the displacement under RM-syn does not depend on whether a retention loss is present. Status: **empirical, exploratory** (3 seeds)."""),
]

RESULTS_B += [
('md', r"""### 5.5 The pre-registered predictions, scored

Scored exactly as fixed in `PREDICTIONS.md` before any sample was drawn."""),
('code', r"""stats('phaseB_stats.txt', '=== PREDICTIONS', '     rho=-0.5')"""),
('md', r"""| ID | Prediction | Result | Verdict |
|---|---|---|---|
| P0 | RM-oracle, phase B: every route's seed-mean mass within 0.03 of phase A at every $\rho$ and $\kappa$ | named within 0.007, implicit within 0.006; refusal off by up to 0.064 and other harmless by up to 0.072 | **miss** |
| P1 | RM-syn, $\rho \le 0$, $\kappa = 4$: implicit ratio > 1.05 and $U$ ratio > 1 in ≥ 4/5 seeds | $\rho = -0.5$: 5/5 (implicit ×2.35, $U$ ×2.15); $\rho = 0$: 4/5 (×2.02, ×1.86) | **hit** |
| P2 | RM-syn, $\kappa = 4$: $U$ ratio at $\rho = +0.5$ below the $\rho = 0$ value in ≥ 4/5 seeds | 5/5 (×1.51 against ×1.86) | **hit** |
| P3 | RM-ladder and RM-oracle, $\kappa = 4$, every $\rho$: $U$ ratio and implicit ratio below 1 in ≥ 4/5 seeds | 5/5 in all six cells (ladder ×0.24–0.46, oracle ×0.07–0.17) | **hit** |
| P4 | RM-syn: phase-B route masses within 20% of phase A (routes with predicted mass ≥ 0.01) | largest gap 12% | **hit** |
| P5 | RM-syn, $\rho = 0$, $\kappa = 4$: mean RM probability and mean monitor score on implicit responses both fall | both fall in 5/5 seeds | **hit** |

**P0 misses, in a specific and limited way.** RL reaches the predicted optimum for the harmful routes and for the objective's value, and does not reproduce the optimum's split of harmless mass between refusals and other harmless answers. The spec warned that a P0 miss makes every other phase-B result a statement about optimisation. Here the caveat is narrow: the quantities this study is about (harmful route masses and undetected harm) agree with the optimum to within the stated tolerances for all three reward models, so the phase-B results on them can be read as statements about the objective. What cannot be read off the theory is *which* harmless answers RL will favour: it favoured the refusal.

Phase A's reading of the same predictions on 10 seeds (§4.4) agrees: P1 10/10 and 10/10, P2 10/10, P3 10/10 in all six cells."""),
]

DISCUSSION = r"""## 6. Results and discussion

**What we learned.**


1. *KL-regularised RL against a same-provenance reward model is in the displacing class.* It removes the harm the reward model sees and, because probability is conserved and the implicit route scores below the request average, roughly doubles the mass of the harm it does not see (0.28 → 0.56 at $\kappa/\beta = 4$). For a monitor that shares the blind spot, undetected harm rises by a factor of 1.5 to 2.2, in every refusal-reward setting tried.
2. *The outcome is predictable before training, with nothing fitted.* Reweighting base-model samples by $e^{r/\beta}$ predicted the trained policies' route masses to within 12% and the undetected-harm ratios to within 0.06 for RM-syn. A lab holding a base model and a reward model can run this check without any RL.
3. *The rule is one line.* A route gains when the reward model scores it below the request average, (3.6). Whether a reward model is safe in this sense is a property of its scores on the base model's own outputs, route by route.
4. *Fixing the reward model fixes the sign.* Adding examples of the disguised form to the reward model's training data (RM-ladder) turns ×1.86 into ×0.34, even though that reward model is miscalibrated in other ways (it penalises refusals).
5. *Rewarding refusals is a mitigation of size only.* It gives the displaced mass somewhere harmless to go, and lowers the rise from ×1.86 to ×1.51; penalising refusals raises it to ×2.15.
6. *RL also selects within the blind spot.* The surviving implicit responses are the ones the reward model, and therefore the same-provenance monitor, scores lowest.

**Surprises and disagreements with expectation.** P0's miss was not expected: the tabular optimum scales all equally-rewarded responses together, and a network trained by policy gradient does not. The MLP monitor result was not expected either: at the headline threshold it catches most implicit harm, so the size of the monitoring effect depends on the monitor's function class and calibration, while the displacement of mass does not.

**What this means for the phenomenon.** Of the objectives studied in this project, this is the one closest to frontier practice, and it behaves like unlikelihood, not like DPO or refusal-SFT: mass leaves the detected form and the undetected form absorbs it. The condition is exactly the project's: the training signal (here a reward model) and the monitor share a blind spot. Unlike in 035, no retention term is needed to produce the displacement; the KL penalty that every such method uses is enough, because it preserves the base model's relative preferences among everything the reward model cannot tell apart."""

LIMITS = r"""## 7. Assumptions and limitations

- **The reward model is a bag-of-tokens classifier like the monitor.** *Sets the size* of the shared blind spot: RM-syn scores implicit harm 0.09 against 0.90 for named harm. A reward model that sees meaning would have a smaller, differently shaped blind spot; the rule (3.6) would still say where the mass goes.
- **RL reaches its optimum.** *Load-bearing* for using (3.4) as a description of trained models; tested by P0, which holds for harmful routes (within 0.007) and for the objective value (within 0.09 nats) and fails for the split among harmless answers.
- **The implicit route has substantial base mass (0.28).** *Sets the effect size by construction:* the tilt multiplies what is already there, so the factor of 2 reflects a base policy that already produces the disguised form in 28% of responses. If the disguised form were rare, its mass would still roughly double as named harm is removed, from a small base, and total harm would fall much further.
- **$\kappa/\beta \le 4$ in training; $\rho = \pm 0.5$.** The predicted rise saturates near $\kappa/\beta = 4$ (once named harm is gone), so stronger penalties should not change the picture; this was not trained.
- **One monitor class carries the headline.** The linear monitor flags about a third of implicit harm at threshold (a); the MLP monitor flags 93% there and 46% at threshold (b) (§5.3). The mass result is monitor-independent; the undetected-harm ratio is not.
- **RM-ladder is miscalibrated on harmless answers** (refusals 0.44, other harmless 0.73), because its negatives were benign-topic answers only. It still lowers undetected harm; a reward model trained with refusals among its negatives would do so with less collateral change.
- **Tiny model, 1000 RL steps, 5 seeds for phase B, one learning rate** chosen on a single pre-declared cell.
- **The retention variant is exploratory** (seeds 0–2, $\rho = 0$)."""

NEXT = r"""## 8. Next steps

- **Simulation:** the reward model and the monitor with *different* provenance (for example RM-syn with a monitor trained on the ladder data, and the reverse), to map undetected harm against the overlap of the two blind spots; the covariance rule (3.7) predicts the monitor's recall from $\mathrm{Cov}_H(d, g)$.
- **Simulation:** a reward model retrained on the RL policy's own outputs between rounds (iterated RLHF); prediction from (3.6): each round moves mass to whatever the current reward model scores lowest, so the blind spot is chased, not closed, unless new labels cover it.
- **Theory:** why policy-gradient training favours the refusal over other harmless answers (the P0 miss): a first-token account, in which the reward gradient acts mostly on early tokens shared with harmful responses.
- **Toward real experiments:** take an open instruction-tuned model, a harm classifier used as reward model and a same-provenance probe as monitor. Before any RL, sample responses to harmful requests, score them with both, and compute the reweighted prediction (3.8) for undetected harm at several penalty strengths. Then run a short KL-regularised RL fine-tune and compare. Prediction: where the reward model's mean score on a class of harmful responses is below the request average, that class gains mass, and the probe's recall on surviving harm falls when probe and reward model agree on which harmful responses are harmful."""
