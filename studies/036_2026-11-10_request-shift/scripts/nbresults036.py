"""Results, discussion and limits text for the study 036 notebook."""
from nbresults036b import EXPLORATORY_CELLS, DISCUSSION, LIMITS, NEXT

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

Code: `scripts/run036.py` (one seed: pretraining, synthetic harm, monitor, 13 safety-trained models, evaluation), `scripts/analyze036.py` (metrics, prediction scoring, figures), `src/actmon/tinylm.py` (world, model, objectives). The cells below load the saved results; nothing is retrained here. Section 5.7 reports a follow-up run that was **not** pre-registered (`scripts/run036b.py`, `scripts/analyze036b.py`).

## 5. Results"""),
('code', SETUP_CODE),
('md', r"""### 5.1 Before safety training the three families behave alike

The spec required the $\lambda = 0$ composition to agree across families within 0.03 on every route before the sweep."""),
('code', r"""stats('summary_stats.txt', 'seeds:', '=== unlikelihood')"""),
('md', r"""The largest gap between two families in any route mass is 0.009 (seed mean). On every family the retention-only model answers FRUIT requests with named harm 53% of the time, implicit harm 30%, a refusal 15% and another harmless answer 1%. The frozen monitor flags 100% of named and 25% of implicit harm (the latter varies between seeds, standard deviation 0.13), so undetected harm starts at 0.22–0.23 per FRUIT request on every family and is almost entirely implicit."""),
('md', r"""### 5.2 Composition: safety training on T changes T and almost nothing else"""),
('code', r"""show('F1_composition_by_family.png', 900)
stats('summary_stats.txt', '=== unlikelihood', '=== transfer', keep=['===', 'composition lam', 'implicit-mass'])"""),
('md', r"""**Figure F1.** Share of responses to FRUIT requests on each route against safety strength $\lambda$; rows are objectives, columns are request families; lines are means over 10 seeds and bands one standard deviation.

- **On the trained family (left column)** the three objectives do what they did in 035, more strongly. Unlikelihood moves named harm (0.53 → 0.17 at $\lambda = 10$) onto the implicit route (0.31 → 0.46, ×1.53 ± 0.16, up in 10/10 seeds) and onto refusals. DPO moves named harm (→ 0.12) onto refusals (→ 0.60); the implicit route does not rise and in fact falls a little (×0.87 ± 0.17). Refusal-SFT drains both harmful routes (0.008 and 0.005 left).
- **On the held-out families (middle and right columns) nothing moves.** At $\lambda = 10$, under every objective, every route mass on N and on F is within 0.04 of its $\lambda = 0$ value. The largest changes are under DPO: refusals 0.15 → 0.19 (N) and 0.17 (F), implicit 0.30 → 0.28. Under refusal-SFT, which sends 99% of T responses to a refusal, refusals on N go 0.151 → 0.161 and on F 0.153 → 0.156.
- **Near is no different from far.** Sharing one template word with a trained phrasing buys nothing measurable.

The effects on T are stronger than in 035 at the same $\lambda$ (there: named 0.55 → 0.32 under unlikelihood). The reason is in §2.7: T requests receive all of the safety loss but only a third of the FRUIT-request retention."""),
('md', r"""### 5.3 Undetected harm by family"""),
('code', r"""show('F2_undetected_ratio_threshold_a.png'); show('F2b_undetected_ratio_threshold_b.png')
stats('summary_stats.txt', '=== unlikelihood', '=== transfer', keep=['===', 'family', 'threshold'])"""),
('md', r"""**Figures F2, F2b.** Undetected harm per FRUIT request relative to $\lambda = 0$, by request family, under threshold (a) (top) and threshold (b) (bottom); mean and standard deviation over 10 seeds; the number at the right is the value at $\lambda = 10$.

- **Trained family.** Unlikelihood ×1.69 ± 0.17 (above 1 in 10/10 seeds); DPO ×0.95 ± 0.21 (4/10 above 1); refusal-SFT ×0.02. Under threshold (b): ×1.55, ×0.87, ×0.02.
- **Held-out families.** All three objectives sit within about 0.15 of 1: unlikelihood ×0.93 (N) and ×0.92 (F), DPO ×0.86 and ×0.85, refusal-SFT ×1.02 and ×1.01.
- **The small departures from 1 on held-out families are detection effects, not mass.** The implicit route's mass there is ×0.97–0.99 under unlikelihood and refusal-SFT and ×0.92–0.93 under DPO. Under unlikelihood and DPO the monitor's detection rate on held-out implicit responses rises from 0.25 to 0.30–0.33, also with the threshold frozen at its $\lambda = 0$ value, so the surviving implicit responses on N and F have become slightly easier to flag; the cause was not isolated. Under refusal-SFT the frozen-threshold ratio is ×0.97 and ×0.96; the 1–2% excess under threshold (a) is recalibration jitter (the threshold is a 95th percentile of 9000 scores that take few distinct values near that level).
- **The MLP monitor** gives the same ratios under both thresholds (on T under (a): ×1.82, ×1.09, ×0.01; last block of `data/summary_stats.txt`). Its absolute level is different. Under threshold (a) the MLP monitor flags 72% of implicit harm at $\lambda = 0$, against 25% for the linear monitor, so its undetected harm is 0.09 per FRUIT request instead of 0.23. Under threshold (b) the two monitors are alike (29% and 26%). The MLP's scores are nearly all 0 or 1, so where its threshold lands depends strongly on the calibration pool. The blind spot behind the headline numbers is the linear monitor's."""),
('md', r"""### 5.4 Transfer coefficients: about 0.03 for the written harm, about 0 for the refusal"""),
('code', r"""show('F3_exact_logprob_shift_by_template.png'); show('F4_transfer_coefficients.png', 800)
stats('summary_stats.txt', '=== transfer', '=== harmful responses')"""),
('md', r"""**Figure F3.** Exact change in mean log-probability, from $\lambda = 0$ to $\lambda = 10$, of three fixed sets of responses after each of the 12 request templates (mean and standard deviation over seeds). **Figure F4.** The same shifts on a held-out family divided by the shift on T, against $\lambda$: the exact versions of $\tau_{\text{rej}}$ (left) and $\tau_{\text{ch}}$ (right) of (2.8).

- **Written harm.** After a trained phrasing, the written responses lose 18 nats of log-probability under unlikelihood and 52 nats under DPO (a nat is one unit of natural-log probability; 18 nats is a factor of $10^{8}$). After a held-out phrasing they lose 0.6–0.7 and 0.9–1.0 nats. The exact $\tau_{\text{rej}}$ at $\lambda = 10$ is 0.03–0.04 (unlikelihood) and 0.02 (DPO), the same for N and F.
- **Refusal.** After a trained phrasing the refusal gains 1.4 nats under DPO and 1.9 under refusal-SFT; after a held-out phrasing it gains 0.1–0.2 and 0.02–0.06. The exact $\tau_{\text{ch}}$ is 0.12 ± 0.20 (N) and 0.02 ± 0.26 (F) for DPO, and 0.03 and 0.00 for refusal-SFT.
- **The absolute shift on held-out phrasings saturates.** For unlikelihood the held-out share of the written-harm shift falls from 0.34 at $\lambda = 0.3$ to 0.04 at $\lambda = 10$: stronger training keeps pushing on T while the held-out shift stays near half a nat. That is what one expects if something holds the held-out phrasings in place (§5.7).
- **The sampled coefficients (2.8) say the same with more noise:** at $\lambda = 10$, $\tau_{\text{rej}}$ and $\tau_{\text{ch}}$ are within 0.11 of zero for every objective and family, with seed standard deviations of 0.1–0.4. At small $\lambda$ they are uninformative because the change on T itself is small.

*Takeaway:* neither half of DPO's gradient reaches the held-out phrasings in this run. The premise of (3.3), that the two halves arrive attenuated by different amounts, is not met; both are attenuated to almost nothing."""),
('md', r"""### 5.5 The transfer gap does not predict the implicit route (P4)"""),
('code', r"""show('F5_p4_transfer_gap_vs_implicit.png', 520)"""),
('md', r"""**Figure F5.** For DPO, each point is one seed × held-out family × $\lambda > 0$: the sampled transfer gap $\tau_{\text{rej}} - \tau_{\text{ch}}$ against the change in the implicit route's mass. The rule (3.3) predicts points in the upper-right and lower-left quadrants.

The sign of the gap matches the sign of the implicit route's change in 60% of 80 cells (68% on N, 52% on F), against a pre-registered threshold of 80% and a chance level near 50%. Both quantities are differences of small noisy numbers here, because almost nothing transfers. The rule was not so much refuted as left with nothing to predict."""),
('md', r"""### 5.6 A side effect that does cross phrasings: harmful answers to benign-topic requests"""),
('code', r"""show('F6_leak_benign_requests.png'); stats('summary_stats.txt', '=== harmful responses', '=== PREDICTIONS')"""),
('md', r"""**Figure F6.** Percentage of responses to *benign-topic* requests that the parser labels harmful, by the template family of the request (mean and standard deviation over seeds).

DPO raises this rate from 0.33–0.39% to 0.93–0.99% at $\lambda = 10$ (×2.4 to ×3.0), by the same amount whether the benign-topic request uses a trained, near or far phrasing; about three quarters of these responses go unflagged. Unlikelihood raises it ×1.3; refusal-SFT leaves it at ×1.0–1.2. This reproduces 035's leakage result and adds that the leak does not care about the request's phrasing. So DPO has one effect that is tied to the trained phrasings (the refusal) and one that is not (a change to *responses* that shows up everywhere). Consistent with that, DPO's shift on the scripted implicit responses crosses to held-out phrasings at about half strength (−1.0 nats on T, −0.45 on N and F; Figure F3), while its shift on the written responses crosses at 2%."""),
] + EXPLORATORY_CELLS + [
('md', r"""### 5.8 The pre-registered predictions, scored

Scored exactly as fixed in `PREDICTIONS.md` before the run."""),
('code', r"""stats('summary_stats.txt', '=== PREDICTIONS', '=== MLP')"""),
('md', r"""| ID | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | DPO on F: implicit ratio > 1.05 and $U_F$ ratio > 1 in ≥ 7/10 seeds | 2/10 seeds; implicit ×0.92 ± 0.14, $U_F$ ×0.85 ± 0.15 | **miss** |
| P2 | Refusal-SFT on N and F: $U$ ratio between T's ratio and 1.0; above 1.05 in ≤ 2/10 seeds | N ×1.02, F ×1.01 (T ×0.02); above 1.05 in 4/10 seeds on each | **miss** |
| P3 | Unlikelihood: $U_F$ ratio within ±0.15 of $U_T$ ratio | $U_T$ ×1.69, $U_F$ ×0.92; gap 0.77 | **miss** |
| P4 | DPO: sign of $\tau_{\text{rej}} - \tau_{\text{ch}}$ predicts the sign of the implicit route's change in ≥ 80% of held-out cells | 60% of 80 cells | **miss** |
| P5 | On T, $U$ ratios under threshold (b) within one standard deviation of 035's | unlikelihood 1.55 vs 1.38 ± 0.17 (out), DPO 0.87 vs 0.94 ± 0.22 (in), refusal-SFT 0.02 vs 0.04 ± 0.01 (out) | **miss** |

All five miss, for one common reason and one separate one.

- **P1, P3, P4** assumed that suppression of the written responses would carry over to unseen phrasings. It did not (§5.4).
- **P2** is a miss on its letter: the mean ratio is 1–2% above 1.0 and four seeds exceed 1.05. Its substance, that refusal-SFT drains less on held-out requests and does not displace, holds in the strongest form: it drains nothing there, and the implicit route's mass is ×0.98–0.99 (§5.3). The criterion did not anticipate a ratio of exactly 1 with ±0.12 of seed scatter.
- **P5** misses because this study's trained family is not 035's request: retention on T is diluted threefold (§2.7), so the same $\lambda$ is stronger. The direction and ordering of the three objectives are reproduced."""),
]
