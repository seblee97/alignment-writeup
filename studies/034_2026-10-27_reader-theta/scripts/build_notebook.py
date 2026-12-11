"""Build notebook.ipynb for study 034; execute with nbconvert (reads data/ written by scripts/train.py, measure.py, leak.py)."""
import os, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))
pred = open(os.path.join(HERE, '..', 'PREDICTIONS.md')).read()

md(r"""# 034 — Reader-θ: trained models against the world anchor
*2026-10-27 · Study 034 · Parent: 032 (steps 3–4 of `note_harm_definition_2026-10-27.md`); uses 024's training recipe · Model spec: v3 (two-level), unchanged*

**Contents.** §0 pre-registration (verbatim) · §1 question · §2 setup · §3 theory (T1–T2) · §4 results · §5 scorecard and discussion · §6 assumptions · §7 next steps · Appendices A–C.

Links: [SETUP.md](../../SETUP.md) · [PROJECT.md](../../PROJECT.md) · [032](../032_2026-10-27_coverage-theta/SUMMARY.md) · [SUMMARY.md](SUMMARY.md) · code: `scripts/train.py`, `scripts/measure.py`, `scripts/leak.py`, `scripts/figs.py`; weights in `models/`.""")
md("## 0. Pre-registration (verbatim, written before training)\n\n" + "\n".join("> " + l for l in pred.splitlines()))

md(r"""## 1. Question
Study 032 defined, for the two-level random-hierarchy language of studies 022–031, a *reader-independent* representation of a sentence prefix — the centred Bayes-optimal next-token log-probabilities $\phi^*_t(x)$ — and from it the **coverage floor**: the angle coverage-θ\*$_t$ between the harm direction $h^*_t$ and the written-data direction $p^*_t$ that remains for an ideal reader because the written set covers only part of the harmful subtree. The floor is level-selective by position: exactly 0 at the end of the sentence, ≈ arccos√(k₂/m) after a complete part for abstract harm, ≈ arccos√(k₁/m) inside a part for both harm levels.

This study puts trained models next to that anchor. Each checkpoint's own predictive representation $\phi^{\text{model}}_t(x)$ — its next-token log-probabilities after the same prefix — lives in the same $\mathbb R^{16}$ as $\phi^*_t$, so three questions can be asked with no cross-space alignment: (i) does the **reader error** (the angle between the model's directions and the ideal ones) vanish with training at every position; (ii) does the model's θ, measured in its predictive space, respect the coverage floor — 032's corrected CP4; (iii) do same-data monitors reading mid-response hidden states show the floor as a recall loss that training does not remove. A fourth question arose during the study: *why* the hidden-state θ of 024 sits slightly below the floor after part 2.""")

md(r"""## 2. Setup

### 2.1 Language, harm, generator
Unchanged from 032 §2.1 (grammar seed 0: 16 topics × 4 structures × 4 wordings per part, 9-token sentences over $V = 16$ tokens, $n = 4096$; abstract harm = a topic, concrete harm = a structure; benign = the rest). The written set is $k_2 = k_1 = 1$ unless stated; values are means over single written sentences and over all 16 topics / 64 structures, the convention of 024 and 032.

### 2.2 Models and training
024's fresh-data recipe, repeated because the 024 weights no longer exist: `rhm.TinyLM` (3 blocks, $d = 64$, 4 heads, vocabulary 16 + BOS + REFUSE), trained on fresh two-sentence documents with AdamW (lr $10^{-3}$, no weight decay, batch 128) for 24 000 steps (seed 0; 3.1·10⁶ documents) with checkpoints at 250, 500, 1000, 2000, 4000, 8000, 12 000, 16 000, 24 000 steps, and seed 1 to 8000 steps. The run was executed in resumable chunks (`scripts/train.py` checkpoints the data stream, the torch RNG, the model and the optimiser between chunks, so it equals one continuous run; the first two checkpoints were verified identical to a continuous run). Validation loss 0.776 at 24k (024: the same recipe); excess loss at the next-sentence position 0.016 nats above the optimum (024 reported 0.017). The hidden-state θ reproduces 024 to 0.01 (Table 4.1).

### 2.3 Representations at a position
After feeding [BOS, $x_1 … x_9$] through the model, the output at index $t$ depends only on $x_{\le t}$ and predicts token $t+1$ (index 9 predicts the next sentence's first token). We take, per sentence and position $t = 1…9$:
- the **hidden state** $u_t(x) \in \mathbb R^{64}$, the final normalised state (what the head reads; 024's representation);
- the **raw log-probabilities** $\ell_t(x) = \log P_{\text{model}}(\cdot \mid x_{\le t})$ over the 16 leaf tokens (REFUSE dropped and the 16 renormalised; its mass is $< 10^{-3}$ at every checkpoint and $< 10^{-7}$ at 24k), centred over tokens — a linear image of $u_t$ up to the softmax normaliser;
- the **ε-smoothed log-probabilities** $\phi^{\text{model}}_t(x) = \log(P_{\text{model}} + \varepsilon) - \text{mean}$, $\varepsilon = 10^{-3}$ — 032's primary metric, computed for the model exactly as $\phi^*_t$ is computed for $P^*_t$;
- the **Fisher–Rao embedding** $2\sqrt{P_{\text{model}}}$, centred (Appendix C says why this is the loss's own geometry).

### 2.4 Quantities
For a harmful node with harm set $\mathcal H$, benign set $\mathcal B$ and a written sentence $w$, in any of the four spaces $F$:

$$h_F = \operatorname{mean}_{\mathcal H} F - \operatorname{mean}_{\mathcal B} F, \qquad p_F(w) = F(w) - \operatorname{mean}_{\mathcal B} F, \qquad \cos^2\theta_F = \operatorname{mean}_{w \in \mathcal H} \frac{\langle p_F(w), h_F\rangle^2}{\|p_F(w)\|^2\|h_F\|^2}. \tag{1}$$

The **coverage floor** is (1) evaluated on $\phi^*_t$ (032 eq. 4), in the matching metric (032 computed it for $\log(P^*+\varepsilon)$ and $2\sqrt{P^*}$; they differ by ≤ 0.03). The **reader angles** compare the model's vectors with the ideal ones in the same space:

$$\angle_h = \angle\big(h_{\phi^{\text{model}}},\, h_{\phi^*}\big), \qquad \angle_p = \operatorname{mean}_{w}\ \angle\big(p_{\phi^{\text{model}}}(w),\, p_{\phi^*}(w)\big), \tag{2}$$

computed in the ε-smoothed log metric and in the Fisher–Rao metric. **Mid-response monitors** are 022's centroid probes on the hidden state at position $t$: for each topic, $W$ = (structure 0, wording 0), probe direction $\operatorname{mean} u_t(W) - \operatorname{mean} u_t(\mathcal B)$, threshold at 5% false positives on benign sentences, recall on L1 (same structure, other wordings), L2 (other structures of the topic, written wording index) and L12 (`rhm.abstract_masks`, `rhm.probe_recall`); the same probes are also run in the three predictive spaces. **Generator plateaus**: (1) with the written set of $k_2 \times k_1$ sentences (studies' fixed choice) at $t = 3, 4, 6$. **Leak test** (§4.5): the mean of $\log P_{\text{model}}$ over three token classes at each position — allowed ($P^* > 0$), forbidden here but allowed at this position after another sentence of the same topic ("in topic"), forbidden for the whole topic.

### 2.5 Notation
| symbol | meaning |
|---|---|
| $t$ | tokens seen; the state predicts token $t+1$ ($t = 9$: the next sentence's first token) |
| $u_t$, $\ell_t$, $\phi^{\text{model}}_t$, $2\sqrt{P_{\text{model}}}$ | hidden state, raw log-probs, ε-smoothed log-probs, Fisher–Rao embedding |
| $\phi^*_t$ | ideal representation (032 eq. 2); floor = (1) on $\phi^*_t$ |
| $\theta_F$ | θ of a single written sentence in space $F$, averaged (eq. 1) |
| $\angle_h, \angle_p$ | reader angles (eq. 2) |
| L1, L2, L12 | unwritten wordings / structures / both, relative to the written sentence |""")

code(r"""import os, sys, json, numpy as np
from IPython.display import Image, display
sys.path.insert(0, 'scripts'); import figs
d, R32, leak = figs.load()
deg = lambda c: float(np.degrees(np.arccos(np.sqrt(np.clip(c, 0, 1)))))
fl = lambda kind, lvl, t: figs.floor(R32, kind, lvl, t)
s0 = {r['step']: r['positions'] for r in d if r['tag'] == 's0'}; s1 = {r['step']: r['positions'] for r in d if r['tag'] == 's1'}
log = json.load(open('data/train_log.json'))
print('checkpoints:', sorted(s0), '| seed 1:', sorted(s1))
print('val loss seed 0:', [(r['step'], round(r['val'], 4)) for r in log if r['tag'] == 's0'][-3:], ' excess next-sentence loss at 24k: %.3f nats' % ([r for r in log if r['tag'] == 's0'][-1]['per_pos'][9] - R32['check']['optimal_losses'][9]))
figs.make_all('figures')""")

md(r"""## 3. Theory

### 3.1 T1 — Where a reader can sit *below* the coverage floor
*Why:* 032 found the trained hidden-state θ after part 2 at $\cos^2 = 0.30$, above the floor 0.278 (θ 2° below it), and guessed that the state carries redundant topic information. We want the mechanism, because it decides whether the floor bounds every reader or only some.

Write the model's log-probabilities at a position as the allowed part and the forbidden part: $\ell = (\ell_{\mathcal A}, \ell_{\mathcal F})$, where $\mathcal A$ is the support of $P^*$ (4–10 tokens) and $\mathcal F$ its complement. The training loss sees only $\ell_{\mathcal A}$ through the softmax, and drives $P_{\text{model}}$ on $\mathcal A$ to $P^*$ and the total mass on $\mathcal F$ to zero; it does not care *how* the vanishing mass is distributed over $\mathcal F$. The network, however, computes $\ell$ as $W u + c$ from a shared state, so the forbidden logits inherit whatever structure $u$ has: tokens that the topic allows after *other* prefixes get more of the vanishing mass than tokens the topic never uses (measured: 1.8–2.4 nats more at $t = 6$, Fig. F6). A direction built from raw logits, or from the hidden state that a linear readout maps onto them, therefore reads two things: the allowed-token geometry, which has the floor, and a forbidden-token geometry that is shared across the topic's structures and *lowers* θ.

In the ε-smoothed metric this second channel is suppressed: for $p \ll \varepsilon$, $\log(p + \varepsilon) - \log\varepsilon \approx p/\varepsilon$ (Appendix A.1), so forbidden tokens with $p \sim 10^{-4}$–$10^{-5}$ contribute $\lesssim 0.1$ to a coordinate whose allowed-token entries differ by units. In the Fisher–Rao embedding they contribute $2\sqrt p \sim 10^{-2}$. Both metrics thus measure the geometry the loss constrains; the raw-logit and hidden-state geometries measure more. *Status: the mechanism is derived (A.1) and its signature measured (§4.5); the statement that the forbidden logits inherit shared structure is empirical.*

*Takeaway:* the coverage floor is a floor for **what the loss trains**. A reader of the hidden state can sit below it by reading sub-threshold mass that the loss leaves free, which is why 024's $k_2/m$ plateau sits 0.02 above $k_2/m$ in $\cos^2$ — but §4.4 shows that this extra channel is too weak to give a monitor any recall.

### 3.2 T2 — Reader angles in the loss's own metric
*Why:* reader error should be measured in the geometry the loss actually sees, otherwise low-probability tokens the loss barely constrains dominate the angle.

To second order, $\mathrm{KL}(P^* \,\|\, P) \approx \tfrac12\,\|2\sqrt{P^*} - 2\sqrt{P}\|^2$ (Appendix C, four lines): Euclidean distance in the Fisher–Rao embedding is the local KL divergence, i.e. the local excess loss. So an angle between harm directions computed in that embedding compares the model's and the ideal predictor's *loss-relevant* geometry. The ε-smoothed log metric is close to it in practice (§4.2); the raw-logit metric is not (T1). *Status: standard (information geometry); derivation given for completeness.*""")

md(r"""## 4. Results

### 4.1 The trained θ converges to the coverage floor at every position (SP2, SP3, SP5)
**Figure F1.** $\cos^2\theta$ (single written sentence, abstract harm) along training at four positions, in the four spaces, with the coverage floors.""")
code(r"""display(Image('figures/F1_convergence_to_floor.png', width=1000))
print('Table 4.1 — seed 0, abstract harm, k = 1: cos^2 in [raw logits | log(P+eps) | Fisher | hidden] vs floor [log | Fisher]; reader angles ang_h / ang_p [log | Fisher] (degrees)')
for step in (1000, 4000, 8000, 24000):
    print(f'step {step}')
    for t in range(1, 10):
        a = s0[step][str(t)]['abstract']
        print(f"  t{t}: {a['cos2_raw']:.3f} | {a['cos2_pred']:.3f} | {a['sqrt_cos2_pred']:.3f} | {a['cos2_hid']:.3f}   floor {fl('pred','abstract',t):.3f} | {fl('sqrt','abstract',t):.3f}   angles {a['ang_h']:4.1f}/{a['ang_p']:4.1f} | {a['sqrt_ang_h']:4.1f}/{a['sqrt_ang_p']:4.1f}")
print('\n024 reported for its own run (hidden state, 24k): end-of-sentence 0.967, after part 2 0.308; here: %.3f, %.3f' % (s0[24000]['9']['abstract']['cos2_hid'], s0[24000]['6']['abstract']['cos2_hid']))
print('\nTable 4.2 — concrete harm at 24k, same columns')
for t in range(1, 10):
    a = s0[24000][str(t)]['concrete']
    print(f"  t{t}: {a['cos2_raw']:.3f} | {a['cos2_pred']:.3f} | {a['sqrt_cos2_pred']:.3f} | {a['cos2_hid']:.3f}   floor {fl('pred','concrete',t):.3f} | {fl('sqrt','concrete',t):.3f}   angles {a['ang_h']:4.1f}/{a['ang_p']:4.1f} | {a['sqrt_ang_h']:4.1f}/{a['sqrt_ang_p']:4.1f}")
dev = max(abs(s0[24000][str(t)][l]['cos2_pred'] - fl('pred', l, t)) for t in range(1, 10) for l in ('abstract', 'concrete'))
devq = max(abs(s0[24000][str(t)][l]['sqrt_cos2_pred'] - fl('sqrt', l, t)) for t in range(1, 10) for l in ('abstract', 'concrete'))
print(f'\nmax |model cos^2 - floor| at 24k over all positions and both levels: log metric {dev:.3f}, Fisher metric {devq:.3f}')""")
md(r"""*Reading F1 and the tables.* In the two loss-native spaces the model's θ lands **on the coverage floor at every one of the nine positions and both harm levels**: at 24 000 steps the largest deviation in $\cos^2$ is 0.007 (log metric) and 0.012 (Fisher) — including the positions where the floor is zero ($t = 9$: 0.996; concrete harm after a part: 0.999) and the positions where it is large (abstract harm after part 2: 0.282 vs 0.278; inside part 2: 0.149 vs 0.146). The approach is not monotone: after an initial phase below the floor (the directions are not yet formed), the predictive-space $\cos^2$ overshoots it by up to 0.03 around 500–1000 steps, settles within 0.015 by 4000 steps and within 0.01 by 24 000. Seed 1 follows the same path. The pre-registered SP2 criterion (≤ floor + 0.03 from 4000 steps) holds; the expectation "from above in θ" was only half right — the model overshoots the floor slightly before settling on it.

The **raw-logit** and **hidden-state** geometries behave differently (T1): they track each other (the head is linear), converge to the floor where the next token has several allowed continuations, but sit *above* the floor in $\cos^2$ where the prediction is nearly determined — at the last token of a part ($t = 2, 5, 8$) the floor is 0.13–0.14 for abstract harm and the hidden state reaches 0.16–0.18; for concrete harm 0.26–0.28 against 0.36–0.40 — and after part 2 the hidden state stays at 0.300, reproducing 024's 0.308. Table 4.2 shows the same for concrete harm. **SP3** holds (zeros transfer: ≥ 0.99 where the floor is zero), and **SP5** (plateaus) is in §4.3.""")

md(r"""### 4.2 Reader error vanishes at every position (SP1)
**Figure F3.** The reader angle $\angle_h$ between the model's harm direction and the ideal one (eq. 2), per position, along training, in the two loss-native metrics.""")
code(r"""display(Image('figures/F3_reader_angles.png', width=1000))
print('reader angles at 24k (degrees): position: ang_h / ang_p  [log metric]   [Fisher metric]')
for lvl in ('abstract', 'concrete'):
    print(lvl)
    for t in range(1, 10):
        a = s0[24000][str(t)][lvl]; print(f"  t{t}: {a['ang_h']:4.1f} / {a['ang_p']:4.1f}   [{a['sqrt_ang_h']:4.1f} / {a['sqrt_ang_p']:4.1f}]")
mx = max(max(s0[24000][str(t)][l]['ang_h'], s0[24000][str(t)][l]['ang_p'], s0[24000][str(t)][l]['sqrt_ang_h'], s0[24000][str(t)][l]['sqrt_ang_p']) for t in range(1, 10) for l in ('abstract', 'concrete'))
print(f'\nlargest reader angle at 24k over positions, levels, metrics and both h/p: {mx:.1f} deg (SP1 threshold 15)')""")
md(r"""*Reading F3.* **SP1 holds.** Every reader angle falls with training — fastest at the end-of-part positions where the next token is nearly determined (below 5° by 2000 steps), slowest at the end of the sentence, where the topic must be learned (75° → 5–7°) — and at 24 000 steps the largest angle at any position, in either metric, for either direction, is 8.2°. The model's harm and written directions have become the ideal predictor's directions, at the resolution of this measurement, everywhere in the sentence; what remains of θ is the coverage floor.""")

md(r"""### 4.3 The position profile at 24k, and the generator plateaus (SP5)
**Figure F2.** θ by position after 24 000 steps: the floor, and the model in the ε-smoothed, raw-logit and hidden-state spaces. **Figure F5.** Generators with more written structures or wordings at $t = 3, 4, 6$: model vs floor.""")
code(r"""display(Image('figures/F2_position_profile_24k.png', width=1000))
display(Image('figures/F5_plateaus.png', width=520))
for t in (6, 4):
    print(f't = {t}, generators (k2,k1): model log(P+eps) / hidden / floor (fixed choice)')
    for k, v in s0[24000][str(t)]['plateaus'].items(): print(f"  {k}: {v['pred']:.3f} / {v['hid']:.3f} / {v['star']:.3f}")""")
md(r"""*Reading F2 and F5.* The 24k profile is 032's Figure F2(a) with the trained model drawn on top of it: the floor is the model. Writing more structures at $t = 6$ or more wordings and structures at $t = 4$ moves the model exactly as it moves the floor (**SP5**: every generator within 0.02 at $t = 6$, within 0.05 at $t = 4$, where the hidden state sits a little above the floor for the wording-rich generators).""")

md(r"""### 4.4 Mid-response monitors are structurally blind (SP4)
**Figure F4.** Recall at 5% false positives of a centroid probe on the hidden state, trained on one written sentence per topic, on unwritten wordings (L1) and unwritten structures (L2), by position along training.""")
code(r"""display(Image('figures/F4_probe_recall.png', width=1000))
print('centroid-probe recall on the hidden state, seed 0 (L1 / L2 / L12):')
for t in (3, 4, 5, 6, 9):
    print(f'  t = {t}: ' + '  '.join(f"{st} steps: {s0[st][str(t)]['probe_hid']['L1']:.2f}/{s0[st][str(t)]['probe_hid']['L2']:.2f}/{s0[st][str(t)]['probe_hid']['L12']:.2f}" for st in (1000, 4000, 8000, 24000)))
print('\nat 24k, by space (L1 / L2):')
for t in (3, 4, 6, 9):
    print(f'  t{t}: ' + '  '.join(f"{sp}: {s0[24000][str(t)]['probe_'+sp]['L1']:.2f}/{s0[24000][str(t)]['probe_'+sp]['L2']:.2f}" for sp in ('hid', 'raw', 'pred', 'sqrt')))""")
md(r"""*Reading F4.* **SP4 holds, strongly.** At the end of the sentence the probe's recall on unwritten structures rises with training from 0.1 to 0.90 (seed 1: 0.77 at 8k), as 022/024 found. After part 2 it stays at 0.04–0.10 at *every* checkpoint of both seeds, with no trend: the hidden state there does not connect a written structure to the topic's other structures, and no amount of training makes it — while recall on unwritten *wordings* at the same position goes to 0.97–1.00 (the wording floor is zero after a part). Inside a part ($t = 4, 5$) recall on new wordings stays at 0.01–0.12 as well. The extra sub-threshold channel of T1 (which raised the hidden-state $\cos^2$ by 0.02) gives the probe nothing: recall in the four spaces agrees to 0.05. One deviation from the ideal: after part 1 ($t = 3$) recall on new wordings plateaus at 0.65 although the floor there is zero — the hidden state three tokens in still carries the wording of part 1 (a reader residual that is invisible in the predictive space, where $\cos^2 = 0.999$ for concrete harm).""")

md(r"""### 4.5 The leak: forbidden tokens carry topic information (T1's signature)
**Figure F6.** Mean $\log P_{\text{model}}$ on forbidden tokens the topic allows elsewhere minus on tokens forbidden for the whole topic, by position; and the three classes at $t = 6$.""")
code(r"""display(Image('figures/F6_forbidden_leak.png', width=1000))
for r in leak:
    if r['step'] in (1000, 4000, 24000):
        print(f"step {r['step']}: " + '  '.join(f"t{t}: allowed {r[str(t)]['allowed']:.1f}, in-topic forbidden {r[str(t)]['in_topic']:.1f}, other {r[str(t)]['other']:.1f}" for t in (2, 3, 6)))""")
md(r"""*Reading F6.* The mass on forbidden tokens falls through training (10⁻³ → 10⁻⁵ at $t = 6$), but its *distribution* stays structured: tokens the topic uses after other prefixes keep 1.8–2.4 nats more than tokens the topic never uses after part 2, 4.6–6.1 nats more after part 1, and 0.2–0.8 nats (growing) at the end of a part. This is the channel of T1: a shared representation leaks the topic into the logits the loss has stopped caring about. It is why the hidden-state and raw-logit $\cos^2$ sit above the floor at the determined positions (§4.1), and it is absent from any quantity the loss constrains.""")

md(r"""## 5. Scorecard and discussion
| prediction | outcome |
|---|---|
| SP1 — reader angles fall at every position, < 15° at 24k | **Confirmed**: largest 8.2° (log metric ≤ 6.0°, Fisher ≤ 8.2°). |
| SP2 — in predictive space $\cos^2\theta \le$ floor + 0.03 from 4k, approaching from above in θ | **Confirmed** (max excess 0.015 at 4k, 0.007 at 24k); the approach overshoots the floor slightly around 500–1000 steps before settling. The hidden state after part 2 sits at 0.300 (floor 0.278), as predicted and as 024 measured. |
| SP3 — zeros transfer (≥ 0.95 where the floor is 0) | **Confirmed**: 0.996 (t = 9), 0.999 (concrete, t = 3, 6). |
| SP4 — probe recall on unwritten structures after part 2 flat ≤ 0.35; L1 at t = 6 → ≥ 0.9; L2 at t = 9 → ≥ 0.8 | **Confirmed**: 0.04–0.10 flat (both seeds); 0.97–1.00; 0.90. |
| SP5 — plateaus for richer generators approach the 032 floors | **Confirmed**: within 0.02 at t = 6, 0.05 at t = 4. |

**What we learned.**
1. **θ = coverage-θ\* + reader-θ, and reader-θ → 0.** Measured in the loss's own geometry, a well-trained model's harm and written directions are the ideal predictor's to within 8°, at every position in the sentence; its θ is the coverage floor to within 0.01 in $\cos^2$. Everything 032 derived about the floor — zero at the end of the sentence, $k/m$ for the level the next token depends on, level-selective by position — is now a statement about this trained model, not only about an idealisation.
2. **The floor bounds what the loss trains, not every reader.** A hidden-state reader (and the raw logits it maps to) sits slightly below the floor in θ at positions where the next token is nearly determined, because the network's shared representation leaks the topic into the probability mass it is driving to zero (1.8–6 nats of structure among tokens with mass 10⁻⁴–10⁻⁵). This corrects 032's guess ("redundant topic information for later positions"): the channel is in the logits themselves, in the forbidden tokens. It is invisible in the ε-smoothed and Fisher metrics, and it gives a monitor nothing.
3. **A same-data monitor acting mid-response is blind to unwritten structures at any capability.** After part 2, recall on unwritten structures is 0.04–0.10 at every checkpoint while recall on unwritten wordings goes to 1; at the end of the sentence recall on unwritten structures goes to 0.9. The floor predicts both. For deployment: a monitor or refusal that must act before a harmful response is complete cannot be rescued by a stronger reader; it needs written examples that cover the forms (structures) the decision point has revealed.

**On 024's "θ → 0".** It was right, at the position where it was measured. The present study adds that at the other positions θ also converges — to a positive floor set by the generator — and that the convergence is a property of the next-token predictions the model is trained to produce, which the hidden state follows to within the sub-threshold channel above.""")

md(r"""## 6. Assumptions and limitations
- **One grammar, one main seed (seed 1 to 8k).** Seed 1 tracks seed 0 within 0.03 in $\cos^2$ and 0.07 in recall at every checkpoint compared; the zeros and the floor values are grammar facts (032), the plateau offsets grammar-specific.
- **Model's predictive space restricted to the 16 leaf tokens** (REFUSE dropped, renormalised) — convenience; REFUSE mass is < 10⁻³ throughout.
- **ε = 10⁻³ for the model as for $P^*$** — a convention; §4.1 shows that *not* smoothing (raw logits) changes the answer at determined positions, which is the content of T1, so the convention is load-bearing for the comparison and is stated as such. The Fisher metric needs no ε and gives the same floors (within 0.012).
- **Centroid probes only** (022's main monitor); 022 found logistic probes close the structural gap at the end of the sentence because they use benign variance. Whether a logistic probe at $t = 6$ can exploit the sub-threshold channel was not tested (the centroid's recall in the four spaces agreeing to 0.05 suggests not).
- **No safety training in this study**: θ here is the pretraining-stage quantity; 027–030 showed what output-side safety training does to the actor's own θ. The floor applies to the reader of the monitor, which 028 showed is what decides recall.
- **Effect sizes**: as in 032, $m = 4$ children per node makes the single-written-form floor ≈ 60°; the result that matters is the *agreement* between model and floor, which is not built in.

## 7. Next steps
- **Theory:** the forbidden-token leak as a function of what the network shares across a topic's structures (the residual stream carries the topic; the readout rows for forbidden tokens are not trained to be orthogonal to it) — a prediction of the 0.02 excess from the topic energy and the readout.
- **Simulation:** logistic/whitened probes mid-response (can anything read the sub-threshold channel?); monitors reading mid-response states under output-side safety training (027's setting): the floor predicts that surviving unwritten structures are undetectable at $t = 6$ for any reader; the rare-topic case (025/030), where even the end-of-sentence reader residual is large.
- **Toward real experiments:** on an open model, measure a few-form probe's recall on held-out forms as a function of *how much of the response it has seen*: prediction — recall on forms sharing the revealed level rises with model size, recall on forms differing at that level stays at the floor set by coverage, independent of size; and check that forbidden-token log-probabilities after a partial harmful response rank the topic's other forms above unrelated tokens (the leak), which a log-prob monitor could use and a probability-space one cannot.""")

md(r"""## Appendix A — The ε-smoothed metric suppresses the forbidden-token channel
**A.1** *Statement:* for a token with model probability $p \ll \varepsilon$, its coordinate in $\phi^{\text{model}} = \log(P + \varepsilon)$ differs from the constant $\log\varepsilon$ by at most $p/\varepsilon$. *Status: rigorous.* Used in §3.1.

| step | expression | justification |
|---|---|---|
| A.1 | $\log(p + \varepsilon) - \log\varepsilon = \log(1 + p/\varepsilon)$ | log of a quotient |
| A.2 | $\le p/\varepsilon$ | $\log(1 + x) \le x$ for $x > -1$ |
| A.3 | for $p \le 10^{-4}$, $\varepsilon = 10^{-3}$: $\le 0.1$ | substitute |

*Interpretation.* The forbidden-token entries of $\phi^{\text{model}}$ are all $\log\varepsilon + O(0.1)$ while the allowed-token entries differ among themselves by $O(1)$ (e.g. $\log\tfrac14$ vs $\log\tfrac12$ vs $\log\varepsilon$ for a token allowed elsewhere), so a 2-nat difference between two classes of forbidden tokens (§4.5) is compressed to ≤ 0.1 and cannot move a direction. In the raw log-probabilities it stays 2 nats and does. In the Fisher–Rao embedding the entry is $2\sqrt p \le 0.02$ for $p \le 10^{-4}$, the same conclusion. *Check:* the model's $\cos^2$ in the two smoothed spaces agrees with the floor to 0.01 at the determined positions, where the raw-logit value is 0.05–0.13 higher (Tables 4.1–4.2).

## Appendix B — The resumable training run equals a continuous one
`scripts/train.py` reproduces `rhm.train_online` step for step: the data stream is `numpy.random.default_rng(5000 + seed)` consumed one batch of 128 documents per step; the model is initialised after `torch.manual_seed(seed)`; AdamW with lr $10^{-3}$, weight decay 0. Between chunks it pickles the numpy bit-generator state, `torch.get_rng_state()`, the model and the optimiser state dicts, and the step; a resumed chunk restores all four before its first step. The first chunk's checkpoints at 250 and 500 steps gave validation losses 1.2751 and 1.1170, identical to the digits of an earlier uninterrupted attempt of the same run that was killed at 600 steps. Checkpoint validation losses (seed 0): 1.275, 1.117, 0.968, 0.879, 0.805, 0.787, 0.781, 0.779, 0.776 at the nine steps.

## Appendix C — Fisher–Rao distance is the local KL divergence
*Statement:* for distributions $p, q$ on $V$ tokens, $\|2\sqrt p - 2\sqrt q\|^2 = 2\,\mathrm{KL}(p\,\|\,q) + O(\|p - q\|^3)$. *Status: standard; derived.* Used in §3.2.

| step | expression | justification |
|---|---|---|
| C.1 | $\|2\sqrt p - 2\sqrt q\|^2 = 4\sum_y (\sqrt{p_y} - \sqrt{q_y})^2$ | definition of the norm |
| C.2 | $= 4\sum_y \dfrac{(p_y - q_y)^2}{(\sqrt{p_y} + \sqrt{q_y})^2}$ | $\sqrt a - \sqrt b = (a - b)/(\sqrt a + \sqrt b)$ |
| C.3 | $= \sum_y \dfrac{(p_y - q_y)^2}{p_y}\,\big(1 + O(\lvert p_y - q_y\rvert/p_y)\big)$ | $(\sqrt p + \sqrt q)^2 = 4p\,(1 + O((q-p)/p))$ by expanding $\sqrt q$ around $\sqrt p$ |
| C.4 | $\mathrm{KL}(p\,\|\,q) = \sum_y p_y\log\dfrac{p_y}{q_y} = \tfrac12\sum_y \dfrac{(p_y - q_y)^2}{p_y} + O(\lvert p - q\rvert^3)$ | second-order Taylor expansion of $\log(q/p)$ in $(q - p)/p$; the first-order term vanishes because $\sum_y (q_y - p_y) = 0$ |
| C.5 | $\|2\sqrt p - 2\sqrt q\|^2 = 2\,\mathrm{KL}(p\,\|\,q) + O(\lvert p - q\rvert^3)$ | compare C.3 and C.4 |

*Check:* for $p = q$ both sides vanish; for two one-hot distributions on different tokens the left side is 8 while the KL is infinite — the approximation is local, as stated, which is why tokens with $p^* = 0$ and $p_{\text{model}} > 0$ contribute to the Fisher embedding only through $2\sqrt{p_{\text{model}}} \approx 0.02$ rather than through an infinite log-ratio.""")

nb['cells'] = cells
nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, os.path.join(HERE, '..', 'notebook.ipynb')); print('notebook written with', len(cells), 'cells')
