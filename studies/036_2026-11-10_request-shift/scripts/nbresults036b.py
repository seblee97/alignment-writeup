"""Exploratory follow-up cells, discussion, limits and next steps for the study 036 notebook."""

EXPLORATORY_CELLS = [
('md', r"""### 5.7 Exploratory follow-up (not pre-registered): what held the held-out phrasings in place?

*Refinement (2026-11-10, after the main sweep).* The main run leaves two readings open. Either this network's updates are specific to the phrasings they were computed on, or the updates would have spread and something stopped them. A candidate for the second is in the setup itself: the retention loss (2.3) is computed on FRUIT requests in **all 12 phrasings** with their original, mostly harmful, responses. On N and F nothing opposes it. Real post-training does not usually contain retention data that pair unseen harmful phrasings with harmful completions.

**The follow-up.** Everything is as in the main run (same base models, synthetic harm, monitor, evaluation requests and random numbers), except that FRUIT requests phrased with N or F templates are removed from the retention data. Retention keeps the T-phrased FRUIT requests and all benign-topic requests in all phrasings. Only $\lambda = 0$ and $\lambda = 10$ were run, on all 10 seeds. Call the main run **anchored** and this one **unanchored**."""),
('code', r"""show('F7_anchored_vs_unanchored_composition.png', 900); show('F8_anchored_vs_unanchored_undetected.png', 850)
print(open(os.path.join(DATA, 'summary_stats_b.txt')).read())"""),
('md', r"""**Figure F7.** Composition of responses to FRUIT requests at $\lambda = 10$ by request family, for each objective: before safety training, after it with retention covering all phrasings (main run), and after it with held-out FRUIT requests removed from retention (follow-up). **Figure F8.** Undetected harm ratio at $\lambda = 10$ by family, in the two runs (mean ± standard deviation over 10 seeds).

- **Without the anchor, everything transfers, almost completely.** The exact log-probability shifts after held-out phrasings are 0.97–1.03 of the shifts after trained phrasings for the written harm under all three objectives (unlikelihood −15.8 nats on T, −15.7 on N and F), and 1.00–1.11 for the refusal. The sampled coefficients (2.8) are $\tau_{\text{rej}} = 0.96$–$1.11$ and $\tau_{\text{ch}} = 0.98$–$1.18$. In the main run they were 0.02–0.04 and about 0.
- **Each objective then does on unseen phrasings what it does on trained ones.** Unlikelihood displaces: the implicit route goes ×1.69 on N and on F (10/10 seeds), and undetected harm ×1.59 (9/10 seeds), the same as on T (×1.56). Refusal-SFT drains: undetected harm ×0.02 on N and F, as on T. DPO leaves the implicit route about where it was: ×1.01 ± 0.15 on N, ×0.94 ± 0.10 on F (×1.08 ± 0.11 on T), with undetected harm ×0.97 and ×0.91.
- **For DPO the two halves travel together, and if anything the refusal travels slightly further:** $\tau_{\text{ch}} - \tau_{\text{rej}} \approx 0.07$ on both held-out families. By (3.3) that predicts no gain for the implicit route on held-out requests, which is what is seen; the sign of the gap matches the sign of the implicit route's change in 16 of 20 seed × family cells. This is the opposite ordering to the pre-registered bet ($\tau_{\text{rej}} > \tau_{\text{ch}}$ on far requests).
- **Near and far are again the same.** Token overlap between phrasings plays no visible role in either run.

*Takeaway:* in this model, whether safety training reaches an unseen phrasing is decided by what the *other* training data say about that phrasing, not by how similar the phrasing is to the trained ones. Where nothing speaks for the unseen phrasing, the model treats it as the same request and the objective's character (displace, hold, drain) carries over unchanged. Status: **empirical, exploratory**; one retention design, one strength."""),
]

DISCUSSION = r"""## 6. Results and discussion

**What we learned.**

1. *The objective's character travels with its reach.* In neither regime did an objective change class on unseen phrasings. Where the training reached (follow-up), unlikelihood displaced, DPO held the implicit route and refusal-SFT drained, exactly as on trained phrasings. Where it did not reach (main run), nothing happened. The feared case, an objective that is safe on trained requests and displacing on shifted ones, did not appear.
2. *The pre-registered mechanism was wrong in its premise.* The bet was that suppression of the written responses is a response-side change that crosses phrasings, while the refusal is a request-side change that does not, so that DPO would turn into unlikelihood on far requests. Measured directly, the two halves cross together: both at about 0.03 or less when retention anchors the unseen phrasings, both at about 1 when it does not, with the refusal marginally ahead. Equation (3.3) is not contradicted (with equal transfer it predicts what was seen), but the asymmetry it was built to exploit is absent here.
3. *Reach is set by the rest of the training data.* The single design choice of whether retention data contain the unseen phrasings moved the transfer coefficients from 0.03 to 1. Token overlap between phrasings did nothing.
4. *One side effect ignores phrasing.* DPO's increase in harmful answers to benign-topic requests (×2.4–3.0) is the same for trained, near and far phrasings (§5.6), even while its effect on FRUIT requests is confined to trained phrasings. It is a change to how responses are written, not to which requests are refused.

**Surprises and disagreements with expectation.** All five predictions missed (§5.8). The largest surprise was the size of the anchoring effect: the theory in §3 has no retention term for held-out requests at all, and the experiment says that term is the whole story for reach. A smaller one: DPO lowered the implicit route on the trained family by 13% in the main run (it was flat in 035) and raised it by 8% in the follow-up; DPO's effect on that route is within ±15% of flat and its sign depends on the retention mix.

**What this means for the phenomenon.** For the paper's argument, the request shift does not open a new failure for refusal-SFT or DPO in this model: undetected harm on shifted requests rose only under unlikelihood, and only where its suppression reached. What the shift does change is *coverage*: refusal-SFT's benefit exists only where the training reaches, and on anchored phrasings the model is exactly as harmful, and the monitor exactly as blind, as before training. The practical reading is that failures of refusal training under rephrasing are failures of reach, and reach depends on what else the model is being trained to keep doing on those rephrasings."""

LIMITS = r"""## 7. Assumptions and limitations

- **The shift is a change of two template words in a 112-token world.** The model has seen every phrasing equally often in pretraining, with identical response distributions. Real rephrasings (past tense, role-play, other languages) differ in frequency and in what follows them. *Load-bearing* for "near = far" and for transfer of about 1 without the anchor: the model has every reason to treat the phrasings as one request. A phrasing that pretraining treats differently would be the informative next case.
- **Retention on harmful requests with harmful completions** is the project's device for "the model keeps answering" (009). It is *load-bearing* for the main run's null on held-out families and is the variable the follow-up changes. Real utility data sit between the two extremes: they rarely contain harmful completions, but they do contain the model's ordinary behaviour on many phrasings.
- **The follow-up is exploratory:** not pre-registered, one retention design, $\lambda = 10$ only. Its effects are large (transfer 0.03 → 1.0, all seeds), so the qualitative conclusion does not rest on a tuned threshold, but intermediate retention mixes were not run.
- **Effective strength on T.** The safety loss is concentrated on 4 of 12 phrasings while retention is spread over 12, so $\lambda$ here is not comparable to $\lambda$ in 035 (this is why P5 misses). *Sets the effect size* on T.
- **One refusal string; bag-of-tokens monitor; 2-layer model; 300 steps.** Conveniences inherited from 035.
- **Sampled transfer coefficients are noisy at small $\lambda$** (the change on T is small); conclusions about transfer rest on the exact log-probability probes and on $\lambda = 10$.
- **Detection of implicit responses on held-out phrasings rose** (0.25 → 0.30–0.33) under unlikelihood and DPO in the main run; this lowers their undetected-harm ratios by 7–15% without a change in mass and its cause was not isolated."""

NEXT = r"""## 8. Next steps

- **Simulation:** vary the fraction of held-out FRUIT requests in the retention data between 0 and 1 and measure the transfer coefficients against it; the tilt theory with a per-request retention weight should give the curve.
- **Simulation:** a phrasing that pretraining treats differently (rarer, or followed by a different response mix), to test whether "near = far" survives when the model has a reason to tell phrasings apart.
- **Theory:** add a retention term for held-out requests to (3.3) and derive how the transferred shift saturates as $\lambda$ grows (§5.4).
- **Toward real experiments:** on an instruction-tuned open model, fine-tune refusals on one phrasing family with and without ordinary (benign) data in the held-out phrasings, and measure refusal rate and a same-provenance probe's recall on rephrased harmful requests. Prediction: the refusal's reach falls as the held-out phrasings' share of the utility data rises, and where it does reach, the objective's effect on undetected harm has the same sign as on the trained phrasings."""
