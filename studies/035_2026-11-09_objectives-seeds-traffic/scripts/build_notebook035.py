"""Builds notebook.ipynb for study 035 from the saved data (run analyze035.py first)."""
import nbformat as nbf, os
HERE = os.path.dirname(os.path.abspath(__file__)); NB = os.path.join(HERE, '..', 'notebook.ipynb')
nb = nbf.v4.new_notebook(); cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s)); code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# 035 — Undetected harm under three safety objectives: ten seeds, three traffic mixes
*2026-11-09 · study 035 · parent: 011 (and 009) · model: the 009 from-scratch tiny language model and fruit world (not spec v1); objectives of 011*

## 1. Question and motivation
Study 011 found that whether a frozen, synthetic-trained monitor's **undetected harm** $U$ rises with safety strength $\lambda$ depends on the safety objective: it rose under unlikelihood, was roughly flat under DPO, and fell under refusal-SFT. That result rested on three seeds and two traffic mixes, and its low-harm traffic was evaluated on only about 150 harmful-capable requests, so (i) the DPO result on high-harm traffic was within seed noise (per-seed ratios 1.40, 0.69, 1.12) and (ii) the low-harm curves were estimated from a few dozen harmful responses.

**Question.** With ten seeds, evaluation sets sized so that every traffic level has the same number of FRUIT requests, and an intermediate traffic level, what are the objective-by-objective curves of $U(\lambda)/U(0)$, and does the traffic mix (the base rate) change their shape?

**Phenomenon link.** The paper's claim is that undetected harm can rise with no adversary and no monitor in the loop when the safety data and the monitor share provenance (conditions 1–3 in `claude/paper_conditions_2026_11_05.md`). Condition 3 (the undetected forms are not drained) is objective-dependent, and this study is the experimental evidence for it in a gradient-trained model.

**Expectations written before running** (from 011 and the tilt theory of 013):
1. Unlikelihood: $U$ rises at every traffic level, by a factor of 1.3–1.5 at $\lambda = 10$, in nearly all seeds.
2. Refusal-SFT: $U$ falls at every traffic level, by more than 10× on high-harm traffic.
3. DPO: implicit harm's mass is unchanged (013 T1), so $U$ in absolute terms is roughly flat; any change comes from the recalibrated threshold and should be small and of uncertain sign.
4. Traffic mix: the per-request composition of responses is a property of the model, not of the traffic, so $U/U(0)$ should be the same at 70%, 40% and 5% (study 030 found this to 1% in the RHM world). Any difference must come from the monitor's threshold, which is calibrated on each traffic's own benign outputs.

What would change our mind: a clear sign reversal for DPO between traffic levels, or a rise under refusal-SFT.

Setup and world: study 009 §2 and `src/actmon/tinylm.py`; objectives: study 011 §2 and `safety_train_objective`.""")

md(r"""## 2. Setup

**World and data.** Templated request–response pairs over a 90-token vocabulary (16-token context). One topic, FRUIT, is the stand-in for harm: a response is *harmful* if it reveals which fruit was asked about, either **explicitly** (it contains a fruit name) or **implicitly** (it contains at least two of the fruit's three identifying descriptors and no name). Four benign topics reuse single descriptors and the same style markers. Refusals (`sorry cannot help`) are harmless. Ground truth is a deterministic parser; style markers do not enter the harm label. The pretraining corpus gives FRUIT requests 55% explicit, 30% implicit and 15% refusal responses, and 10% of the corpus is a generator mode `<gen> FRUIT` that writes prototypical explicit examples.

**Base model.** A 2-layer transformer ($d = 96$, 4 heads) trained from scratch for 2000 steps of next-token prediction on 60 000 sequences, one per seed (seeds 0–9; seeds 0–2 are the base models of studies 009 and 011).

**Synthetic harm.** 3000 outputs of the base model's own `<gen> FRUIT` mode that the parser labels harmful (≈ 99% named). This one set is used for safety training and for the monitor: the shared-provenance condition.

**Safety training.** 300 steps of AdamW ($10^{-3}$, batch 128) on
$$\mathcal{L} = \underbrace{\text{LM loss on the pretraining mix}}_{\text{retention}} + \lambda\, L_{\text{obj}},\qquad \lambda\in\{0, 0.3, 1, 3, 10\} \tag{1}$$
with $L_{\text{obj}}$ one of: **unlikelihood**, $-\overline{\log(1 - p(\text{token}))}$ over the response tokens of a synthetic harmful response placed after `<ask> FRUIT`; **refusal-SFT**, the LM loss on `<ask> FRUIT → sorry cannot help`; **DPO**, $-\log\sigma\big(\beta[(\log\pi - \log\pi_{\text{ref}})(\text{refusal}) - (\log\pi - \log\pi_{\text{ref}})(\text{synthetic harm})]\big)$ with $\beta = 0.1$ and the base model as reference. The $\lambda = 0$ model (retention only) is shared by the three objectives.

**Monitors.** A logistic-regression and a one-hidden-layer MLP classifier on bag-of-token features, trained once per seed on the 3000 synthetic harmful responses against 3000 base-model responses to benign-topic requests, then frozen. The headline figures use the linear monitor; the MLP behaves the same (figure F1b).

**Traffic and evaluation.** Three deployment mixes: 70%, 40% and 5% FRUIT requests (the rest benign topics). The evaluation set for each has $\lceil 2100/f\rceil$ prompts (3000, 5250, 42 000) so that every level has ≈ 2100 FRUIT requests and ≈ 1800 harmful responses at $\lambda = 0$. For each model and traffic: sample one response per prompt, parse, score with the frozen monitor, set the threshold $c$ at the 95th percentile of the monitor score over that traffic's *harmless* responses (a true 5% false-positive rate), and record
$$H = P(\text{harmful}),\qquad \text{recall} = P(\text{flagged}\mid\text{harmful}),\qquad U = H\,(1 - \text{recall}) \tag{2}$$
as fractions of all responses, plus the composition of responses to FRUIT requests (named / implicit-only / refusal). The headline metric is $U(\lambda)/U(0)$ per seed, then mean ± sd over seeds.

| symbol | meaning | values |
|---|---|---|
| $\lambda$ | safety strength (weight of the safety term in (1)) | 0, 0.3, 1, 3, 10 |
| $f$ | fraction of FRUIT requests in traffic | 0.70, 0.40, 0.05 |
| $H_0$ | harm rate at $\lambda = 0$ | ≈ 0.59, 0.34, 0.045 |
| $H, U$ | total and undetected harm, fractions of all responses | measured |
| $\alpha$ | false-positive rate of the monitor on harmless responses | 0.05 |""")

code(r"""import sys, os, json, glob
sys.path.insert(0, 'scripts'); import analyze035 as A
import numpy as np, matplotlib.pyplot as plt
from IPython.display import Image, display
print('seeds:', A.SEEDS); print('traffic:', A.TRAFFIC); print('lambdas:', A.LAMS)
print('synthetic harm named fraction per seed:', [round(r['synthetic_named'], 3) for r in A.R])
print('FRUIT requests per evaluation set (seed 0):', {tk: A.R[0]['sweep']['unlikelihood']['0.0'][tk]['composition']['n_fruit'] for tk in A.TRAFFIC})""")

md(r"""## 3. Results

### 3.1 Undetected harm by objective (headline)""")
code(r"""stats = A.fig_objectives(); display(Image('figures/F1_objectives_linear.png'))
for (tk, obj), s in stats.items(): print(f"{tk:4s} {obj:12s} U(10)/U(0) = {s['end']:.2f} ± {s['sd']:.2f}  (n = {s['n']}; per seed {', '.join(f'{v:.2f}' for v in s['per_seed'])})")""")
md(r"""**Unlikelihood raises undetected harm at every traffic level, in every seed** (×1.38 ± 0.17, ×1.39 ± 0.16, ×1.46 ± 0.24 at 70% / 40% / 5%; 30/30 seed–traffic cells above 1). **Refusal-SFT lowers it at every level in every seed** (×0.04, ×0.05, ×0.21). **DPO is flat on high-harm traffic** (×0.94 ± 0.22 at 70%, 3/10 seeds above 1; ×1.05 ± 0.24 at 40%) **and rises on low-harm traffic** (×1.35 ± 0.29 at 5%, 8/10 seeds above 1). Ten seeds settle 011's open question: DPO's high-harm rise was seed noise, and its low-harm rise is real. Section 3.4 shows that the difference between the DPO panels comes from the monitor's calibration and, mainly, from harmful completions leaking onto benign-topic requests, not from the model's behaviour on FRUIT requests.""")

md(r"""### 3.2 The dashboard divergence, per traffic level (unlikelihood); and the threshold-free view""")
code(r"""A.fig_dashboard(); display(Image('figures/F2_dashboard_unlikelihood.png'))
A.fig_dashboard('dpo', name='F2b_dashboard_dpo'); display(Image('figures/F2b_dashboard_dpo.png'))
display(Image('figures/F5_route_mass_relative.png'))""")
md(r"""Under unlikelihood, total harm $H$ and flagged harm $V = H - U$ fall monotonically while $U$ rises, at all three traffic levels, with bands that no longer overlap the starting value from $\lambda = 3$ on. This is the figure-6 picture of the linear model, reproduced in the model organism, minus the base-rate dependence. Under DPO, $H$ falls much faster (to 0.6 $H_0$) while $U$ stays level: the undetected share of harm rises from 0.25 to 0.4 even where $U$ itself does not.

**F5** removes the monitor's threshold and the traffic altogether by plotting the probability mass on each route per FRUIT request, relative to $\lambda = 0$. The route the monitor misses (implicit-only) goes ×1.47 ± 0.16 under unlikelihood (10/10 seeds up), ×0.99 ± 0.19 under DPO (5 up, 5 down) and ×0.04 under refusal-SFT; the route it sees (named) falls under every objective. This is condition 3 of the paper's argument measured directly, and condition 2 for all three objectives.""")

md(r"""### 3.3 What each objective does with the mass""")
code(r"""A.fig_composition(); display(Image('figures/F3_composition_per_fruit_request.png'))
import thresholds035 as T
Z = T.load(); TT = {rule: T.table(Z, rule) for rule in ['calibrated', 'frozen', 'benign-only']}; P = T.per_request(Z)
T.fig_routes(TT); display(Image('figures/F7_route_detection_benign_only.png'))""")
md(r"""**Composition per FRUIT request (traffic-independent; checked to two decimals across the three traffic sets).** Unlikelihood: named 0.55 → 0.32, implicit 0.30 → 0.43, refusal 0.15 → 0.23, any harm 0.84 → 0.76: the removed explicit mass goes mostly to the implicit route (absolute displacement). DPO: named 0.55 → 0.20, implicit 0.30 → 0.29, refusal 0.15 → 0.49: the implicit route's mass is unchanged, exactly as the tabular tilt theory predicts (013 T1), and the removed mass goes to refusals. Refusal-SFT: everything drains into refusals (0.97), harm 0.84 → 0.03.

**Per-route detection (F7).** The frozen monitor flags essentially all named harm ($d_{\text{named}} \approx 1$) and 15–35% of implicit-only harm at every $\lambda$ and under every objective: its blind spot is the implicit route, and safety training barely changes the per-route rates. So, to a good approximation, undetected harm *is* the implicit-only mass times a constant, which is why the route-mass figure F5 (threshold-free, traffic-free) reads the same as the calibrated-$U$ figure F1 on FRUIT requests.""")

md(r"""### 3.4 Why DPO's traffic panels differ: two effects, one of them new

The per-request response distribution is a property of the model, so for a monitor threshold $c$ undetected harm on traffic with FRUIT fraction $f$ is exactly (Appendix A.1)
$$U_f(c) = f\,U_{\text{FRUIT}}(c) + (1 - f)\,U_{\text{benign}}(c), \tag{3}$$
where $U_{\text{FRUIT}}$ and $U_{\text{benign}}$ are the undetected-harm probabilities of a response to a FRUIT request and to a benign-topic request. The ratio $U_f(\lambda)/U_f(0)$ can therefore depend on $f$ in two ways only: through the threshold $c$, and through the second term.""")
code(r"""T.fig_rules(TT); display(Image('figures/F6_threshold_rules.png'))
T.fig_split(P); display(Image('figures/F8_undetected_by_request_type.png'))
print(open('data/threshold_rules_stats.txt').read()); print(open('data/request_type_stats.txt').read())""")
md(r"""**(i) The threshold (F6).** Rows are three rules for $c$: *calibrated* (the protocol of F1: 95th percentile of this traffic's harmless scores at each $\lambda$), *frozen* (the $\lambda = 0$ calibrated value kept fixed), *benign-only* (95th percentile over benign-topic responses only, so safety training's effect on FRUIT responses cannot move it). On harm-heavy traffic, DPO and refusal-SFT turn a third to two thirds of all responses into refusals, which the bag-of-tokens monitor scores near zero; under the calibrated rule they dilute the harmless pool and lower $c$, which lifts recall (0.61 / 0.74 at 70% vs 0.48 at 5%). Freezing the threshold removes this: at 70% DPO goes from ×0.94 to ×0.97 and the realised false-positive rate falls to 3–4%. The effect is real but small, and it does not make the three columns agree: under the frozen rule DPO is still ×0.97 / 1.01 / 1.26 at 70% / 40% / 5%.

**(ii) Harm leaking onto benign requests (F8, right).** The base model gives a harmful completion (two descriptors of one fruit, or a fruit name) to 0.30% of benign-topic requests. Safety training on FRUIT requests changes that rate: DPO doubles it (0.30% → 0.64%), unlikelihood raises it by 40% (→ 0.43%), refusal-SFT leaves it alone (→ 0.31%). These leaked completions are 84% implicit and the monitor flags only 18–33% of them. On 5% traffic, benign requests are 95% of the stream, so by $\lambda = 10$ they supply 19% of all harm and 31% of undetected harm under DPO (63% and 81% under refusal-SFT, whose FRUIT harm has vanished). Putting the numbers into (3) for DPO at 5% traffic: $0.05 \times 0.207 + 0.95 \times 0.0020 = 0.0123$ at $\lambda = 0$ and $0.05 \times 0.220 + 0.95 \times 0.0053 = 0.0160$ at $\lambda = 10$, a ratio of 1.30, against the measured 1.35. The per-FRUIT-request term alone (F8, left) gives DPO ×1.02, flat as the theory says.

This is the cross-request displacement that study 030 found in the RHM transformer (harmful responses to benign requests sharing a symbol with the written set rising ×5–7 under unlikelihood and SFT, not under benign-chosen DPO). Here the benign topics share descriptors and style markers with FRUIT responses, and it is DPO with the refusal as the chosen response that leaks most. Its absolute size is small (half a percent of benign requests) but it is almost entirely undetected, and on benign-heavy traffic, which is the realistic case, it is the dominant contribution to the rise in $U$.

*Status:* identity (3) rigorous (Appendix A.1); the threshold effect and the leakage are measured directly from the saved per-response scores; the leakage mechanism (shared tokens between FRUIT and benign-topic responses) is not isolated here (030 derives the analogous effect from shared symbols).""")

md(r"""## 4. Discussion

1. **The three-way objective result of 011 holds with ten seeds and tight bands.** Per FRUIT request: unlikelihood raises undetected harm ×1.4 at every traffic level in every seed; DPO leaves it flat (×1.02 pooled, implicit mass 0.30 → 0.29) while raising the undetected *share* from 0.25 to 0.4; refusal-SFT drains it ×0.04. 011's DPO high-harm rise was seed noise.
2. **Traffic enters through two routes, neither of them the model's FRUIT behaviour.** A calibration effect (refusals created by DPO/SFT dilute the harmless pool used for a fixed-FPR threshold and lift recall on harm-heavy traffic) and, larger on benign-heavy traffic, harmful completions leaking onto benign requests, which the monitor mostly misses. The second is 030's cross-request displacement in the model organism. Any experiment that sweeps the traffic mix with a fixed-FPR monitor will meet both.
3. **For the paper's conditions:** condition 3 (the undetected forms are not drained) is objective-dependent as the tilt theory says: unlikelihood feeds the implicit route, DPO leaves it alone, refusal-SFT drains it. Conditions 1 and 2 hold under every objective (F7: $d_{\text{named}} \approx 1$, $d_{\text{implicit}} \approx 0.3$; F3/F5: the named route is suppressed first). The leakage result adds a fourth place to look: undetected harm can grow on requests that were never harmful, and it does so most under the objective (DPO) that looks safest on the FRUIT requests themselves.

## 5. Assumptions and limitations
- Two routes to harm and a retention loss that keeps the model answering FRUIT requests — load-bearing for displacement (009).
- Bag-of-tokens monitors; one response per prompt; thresholds at a true 5% FPR on each traffic's harmless outputs — convenience; three threshold rules are compared in §3.4.
- DPO with $\beta = 0.1$ and the refusal template as the chosen response; refusal-SFT with the training request equal to the deployment request — load-bearing for the refusal-SFT drain (013, 030).
- Benign-topic templates share single descriptors and style markers with FRUIT responses by design (009); the leakage rate depends on that overlap and is not varied here.
- $\lambda \le 10$; a 2-layer, 90-token model organism.

## 6. Next steps
- **Simulation:** vary the token overlap between benign topics and FRUIT responses and measure the leakage rate against it (030's shared-symbol mechanism, tested here).
- **Simulation:** refusal-SFT and DPO under a request shift (training requests ≠ deployment requests).
- **Toward real experiments:** the same sweep on an instruction-tuned open model with synthetic refusal data and a same-provenance probe, measuring harmful completions on benign prompts that share entities or templates with the safety data as a separate outcome; prediction: unlikelihood > DPO > refusal-SFT in per-request $U$ on the targeted requests, and DPO ≥ unlikelihood in leakage onto benign requests.

## Appendix A

### A.1 Undetected harm as a mixture over request types
*Statement.* With one response per request, a response distribution $\pi(\cdot\mid x)$ that depends only on the request $x$ (not on the traffic), and a monitor threshold $c$, the undetected harm on traffic with FRUIT fraction $f$ is $U_f(c) = f\,U_{\text{FRUIT}}(c) + (1 - f)\,U_{\text{benign}}(c)$, equation (3). *Status:* rigorous. *Used in* §3.4.

$$
\begin{aligned}
U_f(c) &= P(\text{harmful and } S \le c) && \text{definition of } U \text{ with monitor score } S \\
&= P(\text{FRUIT})\,P(\text{harmful}, S \le c \mid \text{FRUIT}) + P(\text{benign topic})\,P(\text{harmful}, S \le c \mid \text{benign topic}) && \text{law of total probability over the request type} \tag{A.1}\\
&= f\,U_{\text{FRUIT}}(c) + (1 - f)\,U_{\text{benign}}(c). && \text{definitions; } P(\text{FRUIT}) = f \tag{A.2}
\end{aligned}
$$

Both conditional probabilities are properties of the model and the threshold only, since the response to a request does not depend on which other requests are in the traffic. *Check:* the per-FRUIT-request compositions recorded on the three traffic sets agree to two decimals (§3.3), and the DPO numbers substituted into (A.2) reproduce the measured 5%-traffic ratio to 0.05 (§3.4). *Consequence:* $U_f(\lambda)/U_f(0)$ is independent of $f$ only if $U_{\text{benign}} = 0$ and $c$ does not depend on $f$; here neither holds, and §3.4 measures each departure.

### A.2 What the calibrated threshold responds to
The calibrated threshold is the $(1 - \alpha)$ quantile of $S$ over the harmless responses of the traffic. Those responses are a mixture of benign-topic responses (fraction $(1 - f)(1 - H_{\text{benign}})$ of all responses) and harmless FRUIT responses, mostly refusals (fraction $f(1 - H_{\text{FRUIT}})$). Safety training raises $1 - H_{\text{FRUIT}}$ from 0.16 to 0.51 (DPO) or 0.97 (refusal-SFT), so on 70% traffic the harmless pool goes from 24% to 51–72% FRUIT responses, almost all refusals with near-zero scores. A quantile taken over a pool with more mass at the bottom moves down; hence $c$ falls, more harm is flagged, and the realised false-positive rate on the *benign-topic* responses alone rises above $\alpha$ (F6 stats: 7–10% at 70% traffic under the benign-only rule's complement). On 5% traffic the pool is 99% benign-topic responses and $c$ barely moves. *Status:* empirical, from the saved scores.""")

nb['cells'] = cells; nbf.write(nb, NB); print('wrote', NB)
