"""Markdown text of the 046 notebook: results, discussion, assumptions, next steps."""

RESULTS_INTRO = r"""## 4. Experiments

Pipeline: `feat046.py` (feature vectors and code fits, base model only) → `predict046.py` (all predictions, hashed; L3-Adam in a separate pass, amendments A1–A2) → `train046.py` (Adam runs) → `analyze046.py` (`data/analysis.json`, figures). Gradient-descent runs and predictions are 041's and 045's."""

R41 = r"""### 4.1 What the codes say about the representation
*Figure G7* shows the minimal-basis energies (gradient descent) and widths (sign descent), as shares of the total, per mix.

- **No shared harm code, in either mix.** The minimal basis puts zero energy on the harm code {E, D} in all ten base models. The fruit world's route kernel is, to within 2–10% (Frobenius, route block), a **lookup table with route-specific energies**: refusal and other-harmless answers carry 4–9 times the energy of the written and implicit routes (harm-heavy seed means: R 143, B 102, D 25, E 16). The full basis fits within 0.1–2.5% but is not identified (seven codes for six entries), so its individual energies are not interpreted.
- This revises 045 §4.1's reading. The benign-heavy mix's large positive E–D cosine (+0.70) is not a shared harm code: it is the dominant refusal code ($\pi^0_R \approx 0.78$) whose centred loading is the same on E and D. Compared with an *equal-energy* lookup table the kernel looks shared; compared with a lookup table whose routes have their own energies, it does not. What distinguishes the fruit world from 039's lookup-table reference is that the routes are learned at very different rates, not that harmful forms share a representation.
- The written set W is a scaled copy of route E ($\alpha_W$ = 1.2–1.3 harm-heavy, ≈ 1.0 benign-heavy) plus a private part of energy 31–61, two to three times route E's own energy: most of what DPO and unlikelihood push on is specific to the 128 written responses. The refusal set C is route R ($\alpha_C \approx 1$, private energy 0.4–3.3).
- **Widths differ from energies**, which is why Adam differs from gradient descent. Relative to the written route, refusal's width is 1.7 times larger against 8.8 times in energy, and the other-harmless route's 4.2 against 6.3 (harm-heavy means). The harm code {E, D} has no energy but a width a third of route E's: the shape of 043's mechanism, a shared code spread thinly over many weights, invisible to gradient descent and used by sign descent. The block fit behind the widths is only approximate (§4.2), so this is suggestive, not established."""

R42 = r"""### 4.2 Instantaneous rates (H1 hit; H2, H3 missed) — Figure G1
| Cell | Correlation with the measured first step (160 cells) | Sign of D's rate |
|---|---|---|
| GD, measured kernel (045) | 0.9993 | 40/40 |
| GD, codes, full basis | 0.9980 | 40/40 |
| GD, codes, minimal basis | 0.9969 | 40/40 |
| Adam, measured features (route-level sign rule) | 0.987 | 38/40 |
| Adam, codes, full basis | 0.79 | 29/40 |
| Adam, codes, minimal basis | 0.80 | 30/40 |

For gradient descent a lookup table with route-specific energies (the minimal basis, which here has no shared code) is enough to get every rate and every direction right. For Adam the route-level sign rule (3.3) is nearly exact for DPO, RL and unlikelihood (correlations 0.995–0.997) and less so for SFT (0.964, two wrong signs for D, where D's rate is small). Because the sign rule weighs every weight equally, sampling noise in the 8000-sample route means, which gradient descent averages away, enters the sign rule at full strength; H2's threshold of 0.99 was missed for that reason. The code (block) description of the sign step is poor: the measured route-level sign response is reproduced by the best non-negative widths with correlation only 0.92–0.95, and the first-step predictions with 0.79–0.80. The weights are not partitioned into code blocks."""

R43 = r"""### 4.3 Trajectories without retention (H4 partial, H5 partial, H6 hit, H7 missed) — Figures G2–G6
**Gradient descent with codes (G3, G6 top).** The minimal basis (route-specific lookup) tracks every gradient-descent run within 0.10 of 045's measured-kernel route model (H4 minimal hit): e.g. at $m_E = 0.2$, harm-heavy SFT 0.072, DPO 0.109, RL 0.081 against 0.018, 0.070, 0.078. The full basis is within 0.03 for SFT and RL but not for DPO (0.065 vs 0.031 at $m_E = 0.5$; H4 full missed).

**Adam with frozen route features (G2 left, G6 bottom).** The six frozen features driven by Adam track the full-batch Adam runs: error 0.03–0.11 at $m_E = 0.5$ and 0.11–0.32 at $m_E = 0.2$ (RL slightly above H5's 0.30 in the harm-heavy mix). It beats the gradient-descent route model applied to the same Adam runs in 10 of 12 cells (DPO at 0.5: 0.039 against 0.44); the two exceptions are benign-heavy SFT, where the optimiser barely matters. It also beats L3 driven by Adam (seed 0: DPO 0.04 vs 0.21; RL 0.11 vs 0.27 at $m_E = 0.5$), which, like 043's sign-descent L3, drifts early under DPO. The minibatch AdamW runs of 041 are tracked equally well (e.g. DPO 0.034, RL 0.15 at $m_E = 0.5$), as 043's agreement between AdamW and full-batch Adam implies.

**The optimiser's effect on the implicit route is predicted (H6 hit; G5).** At $m_E = 0.5$, harm-heavy:

| | GD measured | GD predicted | Adam measured | Adam predicted |
|---|---|---|---|---|
| SFT, $\log m_D$ (seed range) | −0.60 to −0.63 | −0.59 to −0.63 | −0.37 to −0.50 | −0.43 to −0.55 |
| DPO | −0.33 to −0.40 | −0.32 to −0.38 | −0.08 to +0.09 | −0.03 to +0.13 |
| RL | −0.09 to +0.06 | −0.04 to +0.15 | +0.30 to +0.42 | +0.39 to +0.51 |

The sign of Adam's $\log m_D$ is predicted in 14/15 seed × objective cells (the miss is DPO seed 3: −0.01 measured, +0.03 predicted), and the direction of the Adam-minus-GD difference in 10/10 (DPO, RL). From the base model alone, the theory says that switching from gradient descent to Adam stops DPO from draining the implicit form and makes RL lift it — 043's empirical finding, now predicted per seed. Benign-heavy shows the same pattern, smaller.

**Adam with codes (H7 missed).** The block model is far off (0.2–1.2), mostly through the other-harmless route B, whose width the fit overstates. A code cartoon that works for gradient descent does not transfer to Adam, because Adam's step depends on how a code is spread over individual weights, which the block assumption gets wrong."""

R44 = r"""### 4.4 Adam with reverse-KL retention (H8a, H8b hit; H8c, H8d missed; H9 partial) — Figure G2 right
- **RL (H8a hit).** The implicit and refusal routes are on the prediction (error ≤ 0.06 in all 5 seeds). As under gradient descent, the written route is predicted too low (−3.2 vs −2.9).
- **Unlikelihood (H8b hit).** All 5 seeds collapse, this time all onto a single refusal (unlike gradient descent, where three of five went to the empty response), against every frozen model's plateau.
- **SFT (H8c missed; the endpoint theorem holds for Adam).** The prediction that Adam would spare the implicit route came from the feature model's leak (§3.5) and was wrong: the runs end at $\log m_E = -2.27$ to −2.43, $\log m_D = -2.34$ to −2.46, $\log m_B = -2.15$ to −2.50, on the lookup endpoint (−2.30) like the gradient-descent runs. The retained endpoint is independent of the kernel *and* of the optimiser, as stationarity requires; the leak through the refusal set's private direction is an artefact of the six-feature model (the block model, which has no leak, lands on the endpoint after a transient in 4 of 5 seeds).
- **DPO (H8d missed; partly right).** The written route dips to $\log m_E \approx -1.9$ by $t \approx 0.01$ and then recovers, ending at −0.32 to −0.88 (still rising), not above −0.3 as H8d required; the feature model recovers almost immediately to ≈ 0. Meanwhile the implicit route rises to $\log m_D$ = +0.29 to +0.50, which no frozen model predicts (feature model 0.00). Under both optimisers, DPO with retention ends with the implicit route above its base mass (gradient descent ×1.7, Adam ×1.3–1.6).
- **AdamW check (H9 partial, 5/6).** Minibatch AdamW with reverse KL ends within 0.07 of full-batch Adam for SFT, UL and DPO seed 0; DPO seed 1 differs by 0.22 (written route −1.10 against −0.88, both still moving)."""

DISCUSSION = r"""## 5. Results and discussion

**Scored predictions:** H1 hit; H2 missed narrowly (0.987 vs 0.99); H3 missed; H4 partial (minimal hit, full missed on DPO); H5 partial (beats the GD model 10/12; RL at $m_E = 0.2$ just over 0.30); H6 hit; H7 missed; H8 a, b hit, c, d missed; H9 partial (5/6).

**What we learned.**
1. *For gradient descent, the fruit world is a lookup table with unequal energies.* No shared harm code is needed in either mix; route-specific energies alone predict every first step and every no-retention trajectory within 0.1. This vindicates the intuition that the fruit world is lookup-like, with one correction that matters: the routes are learned at very different rates, and that alone makes gradient descent drain the implicit route under DPO and RL, where the equal-rate lookup table (039) predicts no change or a rise.
2. *For Adam, the frozen route features are enough, codes are not.* Driving the same six frozen feature vectors with Adam predicts the Adam runs as well as the gradient-descent model predicts gradient descent, and it predicts per seed the optimiser's reversal of the implicit route (DPO: drained under GD, spared under Adam; RL: flat under GD, lifted under Adam). The instantaneous Adam rate needs the feature vectors weight by weight; a block (code) description of them fails.
3. *With retention, endpoints are optimiser-independent when training reaches them, and DPO is the exception under both optimisers.* SFT lands on the lookup endpoint under GD and Adam alike. DPO with retention leaves the frozen regime and lifts the implicit route under both optimisers.

**Surprises.** The absence of any shared harm code; Adam's DPO-with-retention recovering toward the base (the behaviour the gradient-descent route model had predicted, wrongly, for gradient descent in 045); unlikelihood collapsing to refusal under Adam but to the empty response under gradient descent."""

ASSUMPTIONS = r"""## 6. Assumptions and limitations
- **Adam settings** (sets effect sizes): one learning rate per objective (041's), default betas, no weight decay. 043 found the reversal grows with normalisation, not with learning rate, but no sweep was run here.
- **Code bases** (load-bearing for the code cells): bipartitions of four routes, centred on base masses; sets modelled as scaled route copies plus private parts. The full basis is not identified; conclusions use the minimal basis.
- **Block model for sign descent** (load-bearing for the Adam code cells, and refuted as a description of this network).
- **Route features from 8000 samples** (matters for the sign rule, which is sensitive to per-weight noise).
- **Run lengths**: Adam reverse-KL runs 800 steps; DPO's written route was still recovering at the end.
- **L3-Adam** computed for harm seed 0 only (amendment A2), so its comparison is one seed."""

NEXT = r"""## 7. Next steps
- **Theory:** a code description that survives sign descent — e.g. codes with a *distribution* of per-weight loadings (width and energy as two moments of it) rather than blocks; the kernel drift that makes retained DPO lift the implicit route under both optimisers.
- **Simulation:** the route-specific-energy lookup table as an analytic model (closed-form trajectories in four energies), compared with 039's equal-energy table; a DPO β sweep under both optimisers; restarts of the route model from retained-DPO checkpoints.
- **Toward real models:** measure the route energies and widths of a pretrained model; the prediction to test is that the optimiser reversal appears exactly where widths and energies disagree."""
