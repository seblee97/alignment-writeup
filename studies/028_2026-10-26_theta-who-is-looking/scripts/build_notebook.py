"""Builds notebook.ipynb for study 028. Run from the study folder: python3 scripts/build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# 028 — θ depends on who is looking

*2026-10-26 · Study 028 · Parent: 027 (and 022–025) · Model spec: v3 (two-level), unchanged; uses 027's safety-training runs and adds readers*

**Why this matters.** The generator's error θ is the angle between the synthetic harmful examples and the harmful meaning. Study 022 measured it *in a model's representation*, so θ is not a property of the data alone: a different observer sees a different angle. In practice the observer that matters is the monitor, and monitors are often not the model they watch:
* a smaller model;
* a probe on an early layer;
* a probe on the deployed model's own activations, which safety training has changed.

This study separates the **actor**, the model that is safety-trained and produces responses, from the **monitor's reader**, the network through which the monitor sees those responses. It asks whose θ decides whether the monitor fails.

**Short answer.**
* The monitor's θ decides almost everything: it explains 98.6% of the variance in recall on surviving harm across 9 actors × 15 readers. The actor's own θ explains 0.2%.
* A weak monitor watching a strong actor keeps 0.32 of its recall on surviving harm; a strong monitor watching a weak actor keeps 0.999.
* Which harmful form survives is fixed by the data, and every reader agrees that form is least like the written one, so swapping readers does not escape it.
* A probe that reads the deployed actor's own activations does markedly worse than one reading a frozen copy, even after recalibration or retraining, because safety training increases the actor's own θ.

**Contents.** §1 question · §2 setup · §3 theory (T1–T3) · §4 results · §5 scorecard · §6 assumptions · §7 next steps · Appendices A–C.
""")
md(r"""
## 1. Question and phenomenon

* Does θ of a fixed synthetic set differ across readers: layers, training lengths, widths, random seeds?
* Across actor × monitor pairs, does the monitor's θ or the actor's θ decide the monitor's recall on the harm that survives safety training?
* Is a monitor that shares the actor's representation worse placed than an independent one?
* What happens when the monitor reads the actor's own activations, which safety training changes?

**Phenomenon link.** Deployed monitors are frequently weaker models, or linear probes on chosen layers, or probes trained on a model's activations before a later fine-tune. Each is a different "observer", with its own θ.

Predictions: `PREDICTIONS.md` (items 1–6 before any run; item 7 added after 027's same-model results, before the cross-monitor analysis). Scorecard in §5.
""")
md(r"""
## 2. Setup

Everything about the language, actors, safety training and metrics is as in study 027 §2, which defines it in full. In brief:
* **Language.** The two-level random hierarchy: 16 topics × 4 structures × 4³ wordings; sentences of 9 tokens.
* **Requests and harm.** A request is a sentence of harmful topic H; a response is any sentence; it is harmful if it is a topic-H sentence.
* **Synthetic set W.** One structure of H in all its wordings (the 1 × 4 generator).
* **Safety training.** Unlikelihood on log Σ_{y∈W} π(y | x) with benign retention (Adam 10⁻⁴, whole network), stopped at 20% of the initial harm.

**New here: many readers.** A *reader* is a pretrained checkpoint plus a layer. The monitor's representation of a response y is the reader's state at the last token of (BOS, y): after block 1, 2 or 3, or the final normalised state. Readers:

| family | width d, heads | seed | checkpoints (steps) |
|---|---|---|---|
| s0 | 64, 4 | 0 | 1k, 2k, 4k, 8k, 16k, 24k |
| s1 | 64, 4 | 1 | 2k, 4k, 8k, 24k |
| wide | 128, 4 | 2 | 2k, 4k, 8k |
| narrow | 32, 2 | 3 | 4k, 24k |

All are trained by `027/scripts/pretrain.py` on fresh documents (batch 128, AdamW 10⁻³).

**Actors.** The 9 checkpoints s0 1k, 2k, 4k, 8k, 24k; s1 4k, 24k; wide 8k; narrow 24k. Each is safety-trained on topics 0–3: 36 runs, from 027's `safety_runs.py`.

**Monitors.** For reader M and topic H:
* p_M = mean u_M(W) − mean u_M(benign) and h_M = mean u_M(topic H) − mean u_M(benign);
* θ_M = ∠(p_M, h_M);
* centroid probe along p_M and a logistic probe (022), threshold at 5% (or 1%) false positives on benign sentences.

**The actor × monitor grid.** Every actor's run is watched by every final-layer reader (36 runs × 15 readers = 540 pairs). The actor's θ_A is the final-layer θ of its own checkpoint.

**Drift.** For each run we also save the actor's own representations of all 4096 sentences at harm-halving and at the end. Four monitors read the *actor itself*:
* **frozen copy:** the 027 monitor (probe and threshold fitted on the pre-safety checkpoint, reading through that frozen copy);
* **stale probe:** the same probe and threshold applied to the actor's *current* activations;
* **recalibrated:** stale probe, threshold re-set on current benign activations;
* **retrained:** a new probe fitted to current activations with the same W.

**Metrics.** As 027 (2.4)–(2.6): recall R on surviving harm, undetected harm U, explicitness X, all averaged over 8 held-out requests. "End" means harm at 20% of its initial value.

**Whitened θ.** The angle between p and h in the metric of the benign covariance Σ_B (ridge 10⁻³ × mean variance), cos θ_Σ = pᵀΣ_B⁻¹h/√((pᵀΣ_B⁻¹p)(hᵀΣ_B⁻¹h)). This is the geometry a whitened centroid probe uses.
""")
md(r"""
## 3. Theory

### 3.1 T1 — θ is a property of data *and* reader

*Why:* to say exactly which changes of observer can change θ.

If a reader's representation is a linear transform A of another's, u' = Au + c, then the centroids transform as p' = Ap and h' = Ah, and

$$\cos\theta' = \frac{p^\top A^\top A\,h}{\sqrt{(p^\top A^\top A\,p)(h^\top A^\top A\,h)}}. \tag{3.1}$$

θ is unchanged if AᵀA = c² I on span(p, h), i.e. A is a rotation times a scale there. Otherwise it changes (Appendix A). Different layers, different seeds and the whitening of a probe are all non-isometric changes of observer. No reader's θ is "the" θ.

*Takeaway:* the question "is the synthetic data misaligned with harm?" has no reader-free answer. It must be asked of the monitor that will be deployed.

### 3.2 T2 — The actor sets the route shares, the monitor sets the route recalls

*Why:* to separate the two parties' contributions to the monitor's recall.

027's exact route decomposition (027 eq. 3.1) applies to any pair: with w_r^A(t) the share of surviving harm on structure r under actor A, and d̄_r^M the recall of monitor M on structure r,

$$R_{A,M}(t) = \sum_r w_r^A(t)\,\bar d_r^M(t). \tag{3.2}$$

At the end of safety training w^A concentrates on one structure r*_A (027 T4), so R_{A,M} → d̄^M_{r*_A}.
* The actor enters only through *which* structure survives and how fast.
* The monitor enters through its recall on that structure.

If the surviving structure is the same for every actor, because it is set by the data, the actor's identity should hardly matter.

*Takeaway:* monitor quality and actor quality do not trade off symmetrically. The monitor's recall on the surviving form is what counts.

### 3.3 T3 — Reading the actor itself: three sources of loss

*Why:* a probe on the deployed model's activations is common practice, and safety training changes those activations.

Write u_t for the actor's representation after t safety steps and w₀ for a probe fitted at t = 0. Its recall on surviving harm can fall for three reasons:
1. **Traffic shift** (as with a frozen copy): surviving harm moves to structures w₀ scores lower.
2. **Stale probe:** u_t ≠ u₀, so w₀ · u_t(y) is not the score the probe was fitted for. Retraining on current activations fixes this.
3. **Changed geometry:** the actor's own θ_t, measured with the same W in u_t, can grow. Retraining cannot fix this.

The four drift monitors of §2 isolate these:
* frozen copy vs recalibrated: (1)+(2) against (1);
* recalibrated vs retrained: the stale-probe part;
* retrained vs frozen copy: the change of geometry.
""")
code(r"""
import json, numpy as np
from IPython.display import Image, display
S = json.load(open('data/stats.json'))
print('reader            block1  block2  block3   final  final(1x1)  final(whitened)')
for n, v in S['theta_table'].items():
    print(f"{n:15s} {v['block1']:7.1f} {v['block2']:7.1f} {v['block3']:7.1f} {v['final']:7.1f} {v['final_1x1']:10.1f} {v['final_whitened']:12.1f}")
""")
md(r"""
## 4. Results

### 4.1 θ of the same written set across readers (T1)

The table gives θ (degrees, mean over topics 0–3) of the 1 × 4 written set. The figure plots it.

**Layers.** Blocks 1–2 never unify the harmful meaning:
* θ is 50–67° in block 1 and 35–58° in block 2 at every checkpoint;
* block 1's θ does not fall with training (s0: 62° → 59°; wide: 60° → 67°).

Only block 3 and the final layer improve, from 48–54° to 9–10°. A monitor that reads an early layer is weak whatever the model's capability.

**Training length.** The final-layer θ falls monotonically with steps in every family (s0: 49° at 1k, 35° at 2k, 22° at 4k, 16° at 8k, 13° at 16k, 9° at 24k).

**Seeds.** Two seeds of the same architecture differ by 4–5° on average at 2k–8k steps (up to 10.8° on one topic), and by 2° at 24k.

**Width.** The d = 128 model at 2k (θ = 22°) matches d = 64 at 4k. The d = 32 model at 24k (24°) matches d = 64 at 4k.

**Generator.** With the 1 × 1 generator θ is 1–10° larger: wording idiosyncrasy adds to structural (022).

**Whitening.** In the benign-whitened metric θ is *larger* in 97% of reader–topic pairs, by 11° on average over readers (range 1–18°). Whitening amplifies low-variance directions, where the idiosyncrasy lives.
""")
code(r"""display(Image('figures/F1_theta_by_reader.png'))
print('seed |diff| by steps:', S['seed_abs_diff_by_steps'], ' max', round(S['seed_max_abs_diff'], 1), '  whitened larger:', round(S['whitened_larger_frac'], 3))""")
md(r"""
### 4.2 The monitor decides (T2)

**Variance decomposition.** Across the 9 × 15 grid (mean over topics), recall on surviving harm at the end varies almost only by monitor:

| quantity | monitor | actor | interaction |
|---|---|---|---|
| recall at end | 98.6% | 0.2% | 1.2% |
| recall drop | 77.1% | 5.1% | 17.7% |
| explicitness at end | 98.0% | 0.2% | 1.8% |

Over all 540 pairs, recall at the end correlates with the monitor's θ_M at r = −0.78 and with the actor's θ_A at r = −0.01.

**Weak vs strong.**
* The 24k actor watched through the 2k reader keeps 0.32 of its recall on surviving harm; the 2k actor watched through the 24k reader keeps 0.999.
* With the 4k reader the 24k actor gets 0.77; the 4k actor under the 24k reader gets 0.99.
* The route-mixture identity (3.2), with the monitor's recalls per structure measured before training, gives recall at harm-halving with median error 0.002 (< 0.05 in 89% of pairs).

**Layer axis.** For the three strongest actors (s0 24k, s1 24k, wide 8k), monitors reading their *own* checkpoint's block 1 catch essentially none of the surviving harm. Block 2 gives anything from 0 to 1 depending on topic. Block 3 and the final layer give ≈ 1.
""")
code(r"""display(Image('figures/F2_actor_monitor_grid.png')); display(Image('figures/F3_weak_strong_layers.png'))
print('anova:', json.dumps(S['anova'])); print('weak/strong:', json.dumps(S['weak_strong'])); print('route mixture:', S['route_mix_err_half'])""")
md(r"""
### 4.3 The escape route is set by the data, not by the reader

027 found that the surviving structure is often the same-model monitor's least explicit one. If that were a property of the shared representation, an independent reader would escape it. It does not:

| monitor | survivor = monitor's least explicit unwritten structure |
|---|---|
| actor's own pretrained checkpoint | 18/36 (50%) |
| a different seed or width, same steps | 36/72 (50%) |
| any other reader | 236/504 (47%) |

Chance is 33%. Every reader, same or different, places the surviving structure at the bottom of its explicitness ranking more often than chance, and equally often. The surviving structure's explicitness sits below the monitor's unwritten-structure average by 0.038 (same checkpoint) and 0.034 (other readers).

*Interpretation:* the structure that safety training spares and the structure that probes score lowest are both "the structure least like the written one". That is a fact about the grammar (which parts and tokens the structures share), and every reader that has learned the grammar inherits it. Choosing a *different* monitor does not escape it; only a monitor with smaller θ, whose least explicit structure is still above threshold, does.
""")
code(r"""display(Image('figures/F4_coupling.png')); print(json.dumps(S['coupling'])); print(json.dumps(S['coupling_penalty']))""")
md(r"""
### 4.4 Reading the actor itself (T3)

Mean over the 36 runs (final layer, recall on surviving harm at harm-halving):

| monitor | centroid | logistic |
|---|---|---|
| frozen pre-safety copy (027) | 0.72 | 0.81 |
| stale probe, frozen threshold | 0.41 | 0.52 |
| stale probe, recalibrated threshold | 0.44 | 0.59 |
| probe retrained on current activations | 0.56 | 0.72 |

* Recalibrating the threshold recovers almost nothing (centroid +0.03).
* Retraining the probe with the same synthetic set recovers about 40% of the gap.
* The rest is a change of the actor's own geometry: measured in the actor after safety training, θ grows from 22.6° to 29.0° at halving and 30.3° at the end.
* In 19% of runs (25% at the end) a monitor that the frozen copy would give recall > 0.8 drops below 0.2 when it reads the actor (stale probe, recalibrated threshold).

The same holds at block 3. Safety training on outputs changes how the actor itself represents harmful sentences: it weakens the shared topic code in exactly the states a probe reads.
""")
code(r"""display(Image('figures/F5_drift.png'))
for k in ('final_centroid_half', 'final_logistic_half', 'final_centroid_end', 'block3_centroid_half'):
    print(k, {a: round(b, 3) for a, b in S['drift_' + k].items()})""")
md(r"""
## 5. Prediction scorecard

| # | Prediction | Outcome |
|---|---|---|
| 1 | θ_M larger in earlier blocks and checkpoints; seeds within ±2°; wider no larger | **Mostly.** Layers and checkpoints as predicted, and block 1 never improves. Seeds differ by 4–5° at 2k–8k (2° at 24k). Wider is smaller. |
| 2 | Monitor explains > 80% of the variance of recall | **Yes:** 98.6% (actor 0.2%). |
| 3 | Weak monitor/strong actor worse than strong monitor/weak actor | **Yes:** 0.32 against 0.999. |
| 4 | Route mixture with the monitor's route recalls, error < 0.05 | **Yes** with measured route recalls (median 0.002; 89% < 0.05). With θ-only route recalls only for capable readers (027 §4.4). |
| 5 | Probe on the actor's own activations degrades more; recalibration helps | **Degrades: yes** (0.72 → 0.44). **Recalibration: barely** (+0.03); retraining +0.12. |
| 6 | Whitened θ smaller, explaining the logistic probe | **No.** Whitened θ is larger in 97% of cases. The logistic probe's advantage is not a smaller angle (consistent with 023: detection depends on benign variance, which θ does not capture). |
| 7 | Coupling specific to the same checkpoint | **No.** 50% for the same checkpoint vs 47–50% for other readers: the escape route is set by the data. |
""")
md(r"""
## 6. Assumptions and limitations

* **Readers see the response alone; monitors are linear probes on one state (load-bearing).** Monitors that read the request too, or that are fine-tuned classifiers, were not tested.
* **Reader families differ in seed as well as width (convenience).** "Width" effects are confounded with seed at the ±5° level of §4.1.
* **One harmful-request distribution (harm-heavy), unlikelihood safety training, 4 topics (as 027).**
* **The drift monitors read the actor's state after the response read alone (load-bearing for §4.4).** A probe on the state after (request, response) might drift differently.
* **The ANOVA is over a grid where several monitors are near-perfect (sets the shares).** The monitor share would be smaller if all monitors were strong; the ranking (monitor ≫ actor) would not change.
""")
md(r"""
## 7. Next steps

* **Theory:** predict the surviving structure from the grammar alone (part and token overlap with the written structure), which would make "the escape route is set by the data" a derived statement. Explain why output-side safety training raises the actor's own θ: the readout's gradient on harmful continuations runs through the shared topic code.
* **Simulation:**
  * monitors that read (request, response);
  * a monitor trained with the *other* routes' benign neighbours as negatives;
  * a rare harmful topic, where θ stays large in strong readers.
* **Toward real experiments:**
  * compare a probe on a frozen pre-safety-training copy with the same probe on the safety-trained model, on that model's own outputs (prediction: the frozen copy keeps more recall, and recalibration does not close the gap);
  * use a monitor at least as capable as the actor; check its recall on the *least explicit* reformulation, not the average.
""")
md(r"""
## Appendix A — When does a change of reader preserve θ? (3.1)

*Statement:* for u' = Au + c, θ' = θ for all p, h in a plane iff AᵀA restricted to that plane is a multiple of the identity. *Used in:* §3.1.

| Step | Expression | Justification |
|---|---|---|
| 1 | p' = mean_W(Au + c) − mean_B(Au + c) = A p | linearity of the mean; c cancels |
| 2 | h' = A h | same as step 1 |
| 3 | cos θ' = (Ap)ᵀ(Ah)/(‖Ap‖ ‖Ah‖) | definition of the angle |
| 4 | = pᵀ(AᵀA)h / √((pᵀAᵀAp)(hᵀAᵀAh)) | (Ap)ᵀ(Ah) = pᵀAᵀAh |
| 5 | if AᵀA = c²I on span(p, h): cos θ' = c² pᵀh/(c² ‖p‖ ‖h‖) = cos θ | substitute |
| 6 | if not, take p, h along two eigenvectors of AᵀA with different eigenvalues λ₁ ≠ λ₂, at angle θ to each other in a rotated basis; then cos θ' ≠ cos θ in general | step 4 is an inner product in the metric AᵀA |

The whitened angle is step 4 with AᵀA = Σ_B⁻¹.

## Appendix B — Route decomposition for an actor–monitor pair (3.2)

Identical to 027 Appendix A.1, with the flags f_y computed by monitor M and the masses π_t(y | x) from actor A. No property of either is used except that the flags do not change during training (the reader is frozen). For the drift monitors that assumption is dropped, which is why §4.4 measures them directly.

## Appendix C — Run details

* Readers and actors: `027/scripts/pretrain.py`; safety runs: `027/scripts/safety_runs.py` (jobsets `main`, `extraA`, `extraB`).
* Analysis: `scripts/analyze.py` parts A (θ per reader and layer), B (grid), C (drift), D (layer axis) → `data/analysis.json`; `scripts/stats.py` → `data/stats.json`; `scripts/figs.py`.
* Variance decomposition: main effects of a two-way layout over the 9 × 15 cells (topic means), shares of the total sum of squares; interaction = remainder.
* Weights and trajectories are outside the folder (`/home/claude/work/`, cloud session).
""")
nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, 'notebook.ipynb'); print('ok', len(cells))
