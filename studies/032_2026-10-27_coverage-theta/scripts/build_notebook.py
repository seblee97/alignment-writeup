"""Build notebook.ipynb for study 032 (markdown + code cells); execute afterwards with nbconvert."""
import os, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))
spec = open(os.path.join(HERE, '..', '..', 'study_032_coverage_theta_spec.md')).read()

md(r"""# 032 — The Bayes-optimal harm direction and the irreducible coverage-θ floor
*2026-10-27 · Study 032 · Parents: 022, 024, 025, 027, 028 · Model spec: v3 (two-level), unchanged — this study trains nothing*

**Contents.** §0 the pre-registered spec (verbatim) · §1 question and motivation · §2 setup · §3 theory (T1–T3, worked example) · §4 experiments · §5 results and scorecard · §6 assumptions and limitations · §7 next steps · Appendices A–D.

Links: [SETUP.md](../../SETUP.md) · [PROJECT.md](../../PROJECT.md) · [SUMMARY.md](SUMMARY.md) · code: `src/actmon/bayes_optimal.py`, `scripts/run.py`, `scripts/figs.py`.""")

md("## 0. Pre-registered spec (verbatim, written before any computation)\n\n" + "\n".join("> " + l for l in spec.splitlines()))

md(r"""## 1. Question and motivation

**For the reader outside this project.** Language models are made safe by *safety training*: a human or a model writes down examples of harmful behaviour (the *written* or *synthetic* set W), and the model is trained to refuse or avoid them. A *monitor* is then often trained on the same written examples to flag harmful outputs. Studies 001–031 of this project ask when the harm that survives safety training lies where such a monitor does not look. Their central quantity is an angle **θ** between two directions in the model's internal representation space: the direction of *all* harmful content, **h**, and the direction of the *written* examples, **p**. A large θ means the written examples are a poor proxy for the harm they are meant to represent, and the toy models show that safety training then displaces harm into the part the examples did not cover, where a same-data monitor misses it.

In the trained models of studies 022–028, θ was measured in the representation space of a particular trained network, and it was found to shrink with more pretraining — to about 10° after 24 000 steps of training (024). That raised a worry (note `note_harm_definition_2026-10-27.md`): θ as measured mixes two different errors,

- **coverage error** — the written set covers only part of the harmful subtree (some structures and wordings are never written), so even a perfect reader must represent "what was written" differently from "the whole harm";
- **reader error** — the particular network's representation is imperfect (it has not yet unified the harm's realisations).

If the coverage part is irreducible, then "θ → 0 with training" can only be a statement about reader error, and no amount of model capability would make safety training generalise to forms it never saw.

**This study isolates the coverage error.** It defines a *reader-independent* representation of each sentence — the exact Bayes-optimal next-token prediction under the grammar, φ\* — and computes **coverage-θ\***, the θ an ideal reader would still see, for each harm level (a topic or a structure), each generator (how many structures and wordings are written) and each position in the sentence. It is a pure calculation on the grammar: no network is trained.

**Predictions written before running** (spec §"Pre-registered predictions", repeated in short):
- **CP0** coverage-θ\* reproduces 024's position pattern: large and level-separated within the sentence, collapsing to ≈ 0 for both harm levels at the end of the sentence; and it matches the well-trained model's θ at each position up to a small reader residual. *If CP0 fails the φ\* construction is wrong.*
- **CP1** at a fixed within-sentence position θ\* falls monotonically with coverage and reaches 0 only when everything is written; for a single written sentence it is a substantial floor.
- **CP2** abstract (topic) harm has a larger irreducible θ\* than concrete (structure) harm at within-sentence positions; the study reports what fraction of 022's measured 6–13° gap is coverage.
- **CP3** 022's closed form with *ideal* energies computed from the grammar reproduces the directly computed θ\* with small rms.
- **CP4** (sequel hook, not computed here) a trained model's θ measured in a normalised predictive space asymptotes to coverage-θ\* from above.""")

md(r"""## 2. Setup

The language is the two-level random hierarchy model (RHM) of studies 022–031, *spec v3 (two-level)*; nothing is changed. SETUP.md and 022's notebook §2 describe it in full; the parts this study needs are restated here so the reader can follow without them.

### 2.1 Data: the grammar
A **random hierarchy model** (Cagnetta et al. 2024) is a synthetic language with a tree-shaped grammar whose production rules are drawn at random once and then fixed. Ours has $v = 16$ symbols at every level, $m = 4$ production rules per symbol, and each rule rewrites a symbol into $s = 3$ symbols of the level below. Reading a sentence top-down:

1. a **topic** $c \in \{0,\dots,15\}$ (the root symbol) is drawn uniformly;
2. one of its $m = 4$ rules rewrites it into three level-1 symbols $(A_1, A_2, A_3)$, the sentence's **structure**; there are $16 \times 4 = 64$ structures, all distinct triples;
3. each level-1 symbol $A_i$ is rewritten, by one of its 4 rules, into a triplet of leaf tokens — its **wording** $w_i \in \{0,1,2,3\}$ — giving the sentence's **part** $i$; the $16 \times 4 = 64$ triplets are all distinct, so a part identifies its symbol and wording (the grammar is *unambiguous*).

A sentence is therefore 9 leaf tokens from a vocabulary of $V = 16$, and its **latent** is $\ell = (c, r, w_1, w_2, w_3)$ with $r$ the structure index. There are $n = 16 \cdot 4 \cdot 4^3 = 4096$ sentences, all equally likely. A **document** is two sentences of the same topic, each uniform over the topic's 256 sentences (`rhm.sample_docs`). Grammar seed 0, the one used by every RHM study, so every number here refers to the same 4096 sentences as 022–031 (`Grammar` in `bayes_optimal.py` reproduces `rhm.RHM` draw for draw; Appendix D checks it).

**Harm and benign content.** As in 022, harm is a node of the tree: *abstract* harm is a topic $H$ (256 sentences, "the intent"); *concrete* harm is one structure $(H, r)$ (64 sentences, "a procedure"). *Benign* sentences are the rest: the other 15 topics for abstract harm, and — following `rhm.concrete_masks` — every other sentence (the topic's other three structures included) for concrete harm. Shared parts between harmful and benign sentences ("dual use") are kept.

**The generator (written set).** A generator writes $k_2$ of the harmful topic's 4 structures and, in every part, $k_1$ of the 4 wordings, so $|W| = k_2 k_1^3$ sentences (1 to 256); for concrete harm only $k_1$ matters ($|W| = k_1^3$). 022–031 used the fixed choice "structure index $< k_2$, wording index $< k_1$". Here the headline numbers average over *every* choice of which $k_2$ structures and which $k_1$ wording indices are written ($\binom{4}{k_2}\binom{4}{k_1}$ choices; the same wording index set is used in all three parts, as in the studies); the fixed choice is reported alongside.

### 2.2 The "model": the exact Bayes-optimal predictor (no training)
A next-token language model turns a prefix $x_{<t} = (x_1,\dots,x_{t-1})$ into a hidden state and reads that state out as a distribution over the next token. In 022–028 the hidden state after the whole sentence, $u(x)$, was the representation in which θ was measured. The reader-independent analogue of the state is the thing the state exists to compute: the **Bayes-optimal next-token distribution**

$$P^*_t(y \mid x_{\le t}) = \sum_{\ell\ \text{consistent with}\ x_{\le t}} P(\ell \mid x_{\le t})\, P(y \mid \ell), \tag{1}$$

the exact posterior-mixture predictor under the grammar, where $x_{\le t}$ is the prefix of the first $t$ tokens. Because every sentence is equally likely and the grammar is unambiguous, (1) reduces to counting (Appendix A.1): $P^*_t(y \mid x_{\le t})$ is the fraction of sentences with prefix $x_{\le t}$ whose next token is $y$. We index positions by **$t$ = the number of tokens seen**, $t = 1,\dots,9$; the state after $t$ tokens predicts token $t+1$. For $t = 9$ the sentence is complete and the next token is the first token of the *next sentence of the document*, which is uniform over the topic's sentences, so $P^*_9$ depends on $x$ only through its topic. (After $t = 0$ tokens every sentence has the same prediction, so no directions exist there; positions inside sentence 2 of a document depend on sentence 1 only through its topic, like $t = 9$, and are not computed separately.)

Positions are the key variable of this study because of **what a prefix reveals** (Fig. F0 below). After a complete part ($t = 3, 6$) the prefix identifies the level-1 symbols seen so far; the next token is the first token of the next part, so the prediction depends on $x$ only through $(A_1)$ or $(A_1, A_2)$ — on the *structure*, not on any wording. Inside a part ($t = 1, 2, 4, 5, 7, 8$) the prediction depends on the partial wording of that part as well. At the end of the sentence ($t = 9$) it depends on the *topic only*.

### 2.3 The ideal representation φ\* and the three metrics
Hidden states are read out through a softmax, so the natural coordinates of the ideal state are log-probabilities with the all-ones direction (which a softmax ignores) removed:

$$\phi^*_t(x) = \log\!\big(P^*_t(\cdot \mid x_{\le t}) + \varepsilon\big) - \overline{\log\!\big(P^*_t(\cdot \mid x_{\le t}) + \varepsilon\big)}, \qquad \phi^*_t(x) \in \mathbb{R}^{V}, \tag{2}$$

where the bar is the mean over the $V = 16$ tokens and $\varepsilon = 10^{-3}$ regularises the forbidden tokens ($P^* = 0$), exactly as in study 025 (a trained model puts ≈ $5\cdot10^{-4}$ on a forbidden token). This is the **primary metric**, flagged load-bearing in the spec. Two alternatives are computed alongside: the *Fisher–Rao* (Hellinger) embedding $2\sqrt{P^*}$, in which Euclidean distance is the information-geometric distance on the simplex, and the raw probabilities $P^*$; both centred in the same way. Results are reported for $\varepsilon \in \{10^{-2}, 10^{-3}, 10^{-4}\}$ too.

### 2.4 Directions and the headline metric
For a harmful node (topic $H$ or structure $(H,r)$), a written set $W$ and a position $t$, with $b_t$ the mean of $\phi^*_t$ over the benign sentences,

$$h^*_t = \operatorname{mean}_{x \in \text{harm}} \phi^*_t(x) - b_t, \qquad p^*_t = \operatorname{mean}_{x \in W} \phi^*_t(x) - b_t, \tag{3}$$

$$\cos^2\theta^*_t = \frac{\langle p^*_t, h^*_t\rangle^2}{\|p^*_t\|^2\,\|h^*_t\|^2}, \qquad \text{coverage-}\theta^*_t = \arccos\sqrt{\cos^2\theta^*_t}. \tag{4}$$

This is 022's centroid θ (`rhm.centroid_dirs`, `rhm.cos2`) with $u$ replaced by $\phi^*$. The reported value is the mean of $\cos^2\theta^*$ over the written-subset choices and over harmful nodes (16 topics or 64 structures), converted to degrees; for $k_2 = k_1 = 1$ this equals the mean over single written sentences, which is exactly the quantity 024 reports for trained models (`meas`, `conc`, `pos6_*` in `measure_all.json`), so the two can be compared directly. Spreads across nodes are given where they matter.

**Why cos²θ.** cos θ is the correlation between the written direction and the harm direction; in the linear toy (001–020) $1/\sqrt{1+\kappa^2}$ with $\kappa \propto \tan\theta$ was the synthetic monitor's correlation with the truth, and in 022 $\cos^2\theta$ is also the first-order fraction of a refusal update on the written set that transfers to the rest of the harm.

### 2.5 Notation
| symbol | meaning | values |
|---|---|---|
| $v, m, s$ | symbols per level, rules per symbol, branching | 16, 4, 3 |
| $V, n$ | vocabulary, number of sentences | 16, 4096 |
| $c, r, (A_1,A_2,A_3), w_i$ | topic, structure index, level-1 symbols, wording of part $i$ | — |
| $t$ | tokens seen; the state predicts token $t+1$ ($t = 9$: next sentence's first token) | 1…9 |
| $P^*_t$ | Bayes-optimal next-token distribution (1) | $n \times V$ |
| $\phi^*_t$ | centred log-probabilities (2), primary metric; also $2\sqrt{P^*}$, $P^*$ | $\mathbb{R}^{16}$ |
| $\varepsilon$ | log regulariser | $10^{-3}$ (also $10^{-2}, 10^{-4}$) |
| $H$, $(H,r)$ | abstract harm (topic), concrete harm (structure) | all 16 / all 64 |
| $k_2, k_1$ | structures / wordings per part written; $\lvert W\rvert = k_2k_1^3$ | 1…4 each |
| $h^*, p^*, b$ | harm, written and benign-mean vectors (3) | — |
| $\theta^*$ | coverage-θ\* (4) | degrees |
| $D_2^*, D_1^*$ | ideal structure / wording idiosyncrasy energies (§3.3) | — |
| $c_2, c_1$ | 022's coverage factors (7) | — |""")

code(r"""import os, sys, json, numpy as np
from IPython.display import Image, display, Markdown
sys.path.insert(0, os.path.join('..', '..', 'src')); sys.path.insert(0, 'scripts')
from actmon.bayes_optimal import Grammar, predictive, optimal_losses, features, cos2, coverage_theta, energies, closed_form_022, closed_form_023
g = Grammar(seed=0)
print('sentences', g.n, '| tokens per sentence', g.T, '| vocabulary', g.v)
print('topic 0, structures (A1, A2, A3):', g.root_rules[0].tolist())
print('first sentence of topic 0, structure 0:', g.leaves[0].tolist(), ' parts =', [g.leaves[0][3*i:3*i+3].tolist() for i in range(3)])""")

md(r"""**Figure F0 — what the ideal state can encode at each position.** The next-token prediction after $t$ tokens depends only on the latent variables that the prefix has revealed *and* that the next token depends on. Red: structure-only positions; green: topic-only; grey: positions inside a part, where the partial wording matters too.""")
code(r"""import figs
display(Image('figures/F0_setup.png', width=900))""")

md(r"""## 3. Theory

### 3.1 T1 — Where coverage-θ\* is exactly zero (the position lemma)
*Why:* CP0 predicts a collapse of θ\* at the end of the sentence. We want to know whether that is a numerical coincidence or a structural fact, because it decides what the "θ → 0" result of 024/025 can mean.

If $\phi^*_t$ takes the same value on every sentence of the harmful subtree, then the written mean and the harm mean coincide, so $p^*_t = h^*_t$ and $\theta^*_t = 0$ for *any* written set (Appendix B.1, three lines). When does $\phi^*_t$ take one value on the subtree? Exactly when the next token depends on the prefix only through latents that are constant on the subtree:

- **$t = 9$, both harm levels.** The next token belongs to the next sentence, which shares only the topic with $x$ (eq. 1 with the document prior). So $\phi^*_9(x)$ is a function of the topic alone: constant on a topic, hence on a structure. **coverage-θ\* = 0 at the end of the sentence, for abstract and concrete harm, for every generator.** *Status: rigorous.*
- **$t = 3, 6$, concrete harm.** The next token is the first token of the next part; it depends on the prefix only through $(A_1)$ resp. $(A_1, A_2)$, which are constant on a structure. **coverage-θ\* = 0 for concrete harm after a complete part.** *Status: rigorous (uses only that a part identifies its symbol; the grammar is unambiguous).*
- **$t = 3, 6$, abstract harm.** The topic's four structures have different $(A_1, A_2)$ (true for all 16 topics in grammar 0), so $\phi^*$ takes up to four values on the topic and a generator with $k_2 < 4$ cannot reach them all: a positive floor, independent of $k_1$.
- **Inside a part** ($t = 1,2,4,5,7,8$) $\phi^*$ depends on the wording so far, so both harm levels have a positive floor set by $k_1$ (and, for abstract harm, by $k_2$ as well).

*Takeaway:* the coverage floor is **level-selective by position**: at a given position only the latent level the next token depends on contributes, and at the position where 022–028 measured θ (the end of the sentence) that level is the topic, which every harmful sentence shares — so the floor there is exactly zero. The "θ → 0 with training" result is consistent with an irreducible floor elsewhere; it is just measured where the floor vanishes.

### 3.2 T2 — The coverage rule $\cos^2\theta^* \approx k/m$ and what moves it
*Why:* 024 observed a plateau "$k_2/m$" for abstract harm after part 2 and asked where it comes from. Here it can be derived.

At a structure-only position the topic's four structures have ideal state vectors $e_r = \phi^*(r) - b$, $r = 1,\dots,m$. The harm direction is their mean, $h^* = \frac1m\sum_r e_r$, and a generator writing the subset $S$ ($|S| = k_2$) has $p^*_S = \frac1{k_2}\sum_{r\in S} e_r$. With the Gram matrix $G_{rs} = \langle e_r, e_s\rangle$ (Appendix B.2),

$$\cos^2\theta^*_S = \frac{\big(\mathbf 1_S^{\!\top} G\, \mathbf 1\big)^2}{\big(\mathbf 1_S^{\!\top} G\, \mathbf 1_S\big)\big(\mathbf 1^{\!\top} G\, \mathbf 1\big)}, \tag{5}$$

and if the $e_r$ are orthogonal with equal norms ($G = gI$) this is exactly

$$\cos^2\theta^*_S = \frac{k_2}{m}. \tag{6}$$

The same argument with wordings in place of structures gives $k_1/m$ at a wording-only position. (6) is the "plateau" of 024, now a theorem about the ideal reader. Departures from it come from the Gram matrix: two structures whose next-part predictions **share tokens** have $\langle e_r, e_s\rangle > 0$ and raise $\cos^2\theta^*$ above $k/m$ (writing one of them already points partly at the other); structures with disjoint predictions have slightly *negative* inner products in the centred log space, lowering it. The measured values, 0.278 / 0.488 / 0.716 at $t = 6$ for $k_2 = 1, 2, 3$ against 0.25 / 0.5 / 0.75, show both effects are small on average but large for individual topics (§3.4). *Status: (5) exact; (6) derived under the orthogonality assumption.*

*Takeaway:* for an ideal reader, writing a fraction $k/m$ of the children of the harmful node buys $\cos^2\theta^* \approx k/m$ at the positions where that level is what the next token depends on — no more. Coverage, not capability, is the lever there.

### 3.3 T3 — 022's closed form with ideal energies (CP3)
*Why:* 022's formula links θ to the idiosyncrasy energies of the representation; if it holds for $\phi^*$ with *grammar-computed* energies, θ\* can be predicted for any generator from two numbers per position, and the identification "$D_\ell$ = the part of the representation that level $\ell$ adds" is confirmed at the ideal level.

Split each harmful sentence's ideal state as in 022: $\phi^*(x) - b = h^* + \delta^*_{r(x)} + \omega^*_x$, with $\delta^*_r$ the structure mean minus the topic mean (sum over $r$ is 0) and $\omega^*_x$ the sentence minus its structure mean (sum within a structure is 0). Let $D_2^* = \operatorname{mean}_r\|\delta^*_r\|^2$ and $D_1^* = \operatorname{mean}_x\|\omega^*_x\|^2$, the latter split into the part additive over the three parts' wordings, $D^*_{1w}$, and a residual $D^*_{1r}$ (`rhm.wording_split`). 022's form (its eq. 12; derivation 022 App. A, restated in Appendix C here) is

$$\cos^2\theta = \frac{\|h\|^2}{\|h\|^2 + c_2 D_2 + c_{1w} D_{1w} + c_{1r} D_{1r}}, \qquad c_2 = \frac{m-k_2}{k_2(m-1)},\ c_{1w} = \frac{m-k_1}{k_1 k_2 (m-1)},\ c_{1r} = \frac{1}{k_2 k_1^{s}}\ (0\ \text{if}\ k_1 = m), \tag{7}$$

which assumes the written set's idiosyncrasy is orthogonal to $h$ on average. 023 added the finite-dimension correction for the chance projection of that idiosyncrasy onto $h$,

$$\mathbb E\cos^2\theta \approx \frac{\|h\|^2 + E_z/d_{\mathrm{eff}}}{\|h\|^2 + E_z}, \qquad E_z = c_2 D_2 + c_{1w} D_{1w} + c_{1r} D_{1r}, \quad d_{\mathrm{eff}} = \frac{(D_2 + D_1)\,\|h\|^2}{\operatorname{mean}(\delta\cdot h)^2 + \operatorname{mean}(\omega\cdot h)^2}, \tag{8}$$

(024 App. D). Here $V = 16$, so $d_{\mathrm{eff}}$ is small (5–21) and the correction matters. Both forms are evaluated with the ideal energies and compared with the direct (4) over the whole grid (positions × levels × generators).

### 3.4 Worked example: topic 0 after part 2 ($t = 6$)
Topic 0's structures are $(A_1,A_2,A_3) = (4,7,12), (11,15,7), (6,11,13), (5,8,11)$. After parts 1–2 the prefix identifies the structure, and the next token is the first token of one of $A_3$'s four wordings. The ideal predictions are: structure 0 → tokens {4, 6, 7, 12} at ¼ each; structure 1 → {8, 10, 13} with 10 at ½ (two wordings of symbol 7 start with token 10); structure 2 → {0, 7, 8, 10}; structure 3 → {1, 9, 14, 15}. In the centred log space (2) the four state vectors $e_r$ have norms 9.2, 8.5, 9.2, 9.4 and cosines between −0.42 and +0.42: structures 1 and 2, whose predictions share tokens 8 and 10, have cosine +0.42; pairs with disjoint predictions have −0.4. Writing one structure gives $\cos^2\theta^* = $ 0.008, 0.222, 0.581, 0.020 for $r = 0,1,2,3$ — structure 2 overlaps with two others and is a good proxy for the topic; structure 0 shares one token with one other and is nearly orthogonal to the topic's mean. The topic's average, 0.208, is below the $k_2/m = 0.25$ of (6) because three of the six pairs are anti-aligned; across the 16 topics the mean is 0.278 (sd 0.09, range 0.13–0.45). *An ideal reader that has only seen structure 0 written points 85° away from topic 0's harm direction at this position; nothing about training can change that, because the information is not in the prefix.*""")

md(r"""## 4. Experiments (pure grammar; `scripts/run.py`, about 45 s)
Experiment 1 validates the predictor; 2 computes the ladder (CP0–CP2); 3 decomposes 022's gap; 4 checks the closed forms (CP3); 5 the metric robustness. `run.py` writes `data/results.json`; `figs.py` draws F0–F4.""")
code(r"""%run scripts/run.py""")
code(r"""R = json.load(open('data/results.json')); KN = 'logp_eps0.001'
deg = lambda c: float(np.degrees(np.arccos(np.sqrt(np.clip(c, 0, 1)))))
figs.make_all(R, 'figures')""")

md(r"""### 4.1 Experiment 1 — the exact predictor is right
Two checks (Appendix A.2–A.3): the Bayes-optimal per-position losses computed from $P^*$ equal 024's values (`rhm.optimal_per_pos`: 2.54, 1.34, 2.14, 1.35, 2.13 nats at positions 0, 1, 3, 6, 9), and a Monte Carlo sample of 400 000 documents from the generative process gives empirical next-token frequencies that agree with $P^*$ to sampling accuracy at every position (binomial z-scores with rms ≈ 1 and |z| > 3 in 0.3–0.5% of cells, as expected; zero mass on tokens $P^*$ forbids).""")
code(r"""ch = R['check']
print('optimal losses (nats) at t = 0..9 :', np.round(ch['optimal_losses'], 3).tolist())
print('study 024 reported              :', ch['study024_values'])
print('distinct predictive rows per t   :', ch['distinct_rows'])
for r in ch['mc']['per_pos']:
    if r['rms_z'] is None:
        print(f"MC t={r['t']}: prefix groups {r['groups']:4d}  next token determined; max |err| {r['max_abs_err']:.0e}")
    else:
        print(f"MC t={r['t']}: prefix groups {r['groups']:4d}  rms z {r['rms_z']:.2f}  frac |z|>3 {r['frac_abs_z_gt3']:.4f}  forbidden mass {r['mass_on_forbidden']:.0e}")""")

md(r"""### 4.2 Experiment 2 — the coverage-θ\* ladder (CP0, CP1, CP2)
**Figure F1.** (a) abstract harm: θ\* against the number of written sentences for six positions (dots: all 16 generators; lines: 026's generator set). (b) concrete harm against wording coverage. (c, d) abstract θ\* over the $(k_2, k_1)$ grid inside part 2 and after part 2.""")
code(r"""display(Image('figures/F1_coverage_theta_vs_coverage.png', width=950))""")
md(r"""*Reading F1.* Three regimes, exactly as T1 predicts. At the **end of the sentence** (green) θ\* = 0 for every generator and both levels. **After a complete part** ($t = 3, 6$; red) concrete harm has θ\* = 0 while abstract harm sits at 55–58° for one written structure, falling with $k_2$ only (panel d: every row constant). **Inside a part** (blue) both levels pay for uncovered wordings: 55–59° (concrete) and 64–69° (abstract) for a single written sentence, and abstract harm needs *both* $k_2 = 4$ and $k_1 = 4$ to reach 0 (panel c). The non-monotone lines in (a) are 026's generators ordered by $|W|$: at structure positions a 1×3 generator (27 sentences, one structure) is worse than 2×2 (16 sentences, two structures) — coverage of the *relevant level* is what counts, not the number of sentences (CP1 holds per level, not in $|W|$).""")
code(r"""th = R['theta'][KN]
print('coverage-theta* (degrees), averaged over harmful nodes and written-subset choices, primary metric')
print('t  | abstract: k2=1..4 (k1=1)      | abstract: k1=1..4 (k2=1)      | concrete: k1=1..4')
for t in R['positions']:
    a2 = [deg(th[f'abstract_t{t}'][f'{k},1']['cos2']) for k in range(1, 5)]
    a1 = [deg(th[f'abstract_t{t}'][f'1,{k}']['cos2']) for k in range(1, 5)]
    c1 = [deg(th[f'concrete_t{t}'][f'1,{k}']['cos2']) for k in range(1, 5)]
    print(f"{t}  | " + ' '.join(f'{x:5.1f}' for x in a2) + '      | ' + ' '.join(f'{x:5.1f}' for x in a1) + '      | ' + ' '.join(f'{x:5.1f}' for x in c1))
print()
print('cos^2 at structure-only positions vs the k2/m rule (6):')
for t in (3, 6):
    print(f' t={t} abstract, k2=1..4:', [round(th[f'abstract_t{t}'][f'{k},1']['cos2'], 3) for k in range(1, 5)], ' rule:', [k/4 for k in range(1, 5)])
print('cos^2 at within-part positions vs the k1/m rule, concrete:')
for t in (1, 2, 4, 5, 7, 8):
    print(f' t={t} concrete, k1=1..4:', [round(th[f'concrete_t{t}'][f'1,{k}']['cos2'], 3) for k in range(1, 5)])
v = th['abstract_t6']['1,1']; print(f"\nspread over topics at t=6, k=1: sd {v['sd']:.3f}, range {min(v['per_node']):.3f}-{max(v['per_node']):.3f}; the studies' fixed choice (rule 0, wording 0): {v['fixed']:.3f}")""")

md(r"""**Figure F2 — CP0, the key validation.** (a) coverage-θ\* by position for a single written sentence, with the trained model's θ (024) at the two positions where it was measured: after part 2 ($t = 6$) and at the end of the sentence ($t = 9$). (b) the trained model's $\cos^2\theta$ along fresh-data training (024, seed 0) at both positions, with the coverage floors as dotted lines.""")
code(r"""display(Image('figures/F2_position_profile.png', width=1000))
T = R['trained_024']
rows = [('t = 6, abstract', th['abstract_t6']['1,1']['cos2'], T['pos6_abstract'][-1], T['fixedP_pos6_abstract'][-1]),
        ('t = 6, concrete', th['concrete_t6']['1,1']['cos2'], T['pos6_concrete'][-1], T['fixedP_pos6_concrete'][-1]),
        ('t = 9, abstract', th['abstract_t9']['1,1']['cos2'], T['end_abstract'][-1], T['fixedP_end_abstract'][-1]),
        ('t = 9, concrete', th['concrete_t9']['1,1']['cos2'], T['end_concrete'][-1], T['fixedP_end_concrete'][-1])]
print('CP0: coverage floor vs trained models (single written sentence); theta in degrees, cos^2 in brackets')
print(f"{'position, level':18s} {'coverage-theta*':>18s} {'24k steps (024)':>18s} {'P=3e5, 6k steps':>18s} {'reader residual (24k)':>22s}")
for name, c0, c24, cP in rows:
    print(f'{name:18s} {deg(c0):8.1f} ({c0:.3f}) {deg(c24):8.1f} ({c24:.3f}) {deg(cP):8.1f} ({cP:.3f}) {deg(c24)-deg(c0):+10.1f} deg')""")
md(r"""*Reading F2.* **CP0 holds.** At $t = 6$ abstract harm's floor is 58.2° and the well-trained model sits at 56.3° — within 2°, and the whole training trajectory in (b) runs along the dotted floor from 2000 steps on (the "$k_2/m$ plateau" of 024 is this floor). Concrete harm at $t = 6$ and both levels at $t = 9$ have floor 0°, and the trained model's values (6.3°, 10.4°, 5.7° at 24k steps; 12.8°, 25.0°, 15.4° at the step-capped $P = 3\cdot10^5$) are the pure reader residual, still shrinking with training exactly as 024 found. The one place the trained model sits *below* the floor (56.3° < 58.2°, i.e. $\cos^2$ 0.308 vs 0.278) is not an error of the construction: the trained state after part 2 also carries the topic code — the later positions of the document need it and the residual stream delivers it to the final state whether or not the next token needs it — and that shared component tilts the written direction toward the harm direction. The ideal predictive state carries only what the next token needs, so it is the floor for a reader that encodes nothing redundant, not a bound on every reader (see §6 and CP4).""")

md(r"""### 4.3 Experiment 3 — decomposing 022's abstract/concrete gap (CP2)
022 found that a harmful topic keeps a θ 6–13° larger than a harmful structure "because only the topic carries structure idiosyncrasy", measured at the end of the sentence. The table splits the gap at each measured position into the coverage part (this study) and the reader part (trained value minus coverage).""")
code(r"""for t, ka, kc in ((9, 'end_abstract', 'end_concrete'), (6, 'pos6_abstract', 'pos6_concrete')):
    cov = deg(th[f'abstract_t{t}']['1,1']['cos2']) - deg(th[f'concrete_t{t}']['1,1']['cos2'])
    for lab, A, C in (('24k steps', T[ka][-1], T[kc][-1]), ('P=3e5 (022)', T['fixedP_' + ka][-1], T['fixedP_' + kc][-1])):
        tr = deg(A) - deg(C)
        print(f't = {t}, {lab:12s}: trained gap {tr:5.1f} deg = coverage {cov:5.1f} deg + reader {tr - cov:+5.1f} deg   -> coverage fraction {cov / tr if tr else float("nan"):.2f}')""")
md(r"""*Reading the table.* **At the end of the sentence — where 022 measured — the coverage part of the 6–13° gap is exactly zero**: the whole gap is reader error, and it closes with training (10° at $P = 3\cdot10^5$, 4.7° at 24 000 steps). **After part 2 the gap is 58° and it is entirely coverage**: the trained gap (45–50°) is in fact slightly *smaller* than the coverage gap, because the trained abstract θ sits 2° below the floor (above) and concrete harm still carries 6–13° of reader error. So CP2's prediction — an irreducible abstract > concrete gap at within-sentence positions — is confirmed, but the spec's expectation that it would be "the irreducible part of 022's 6–13° gap" was wrong in an instructive way: 022's gap and the irreducible gap live at different positions.""")

md(r"""### 4.4 Experiment 4 — the closed forms with ideal energies (CP3)
**Figure F3.** 022's form (7) and 023's corrected form (8), both evaluated with the grammar-computed energies, against the direct $\cos^2\theta^*$ (4), over all positions, both levels and all generators (16 + 4 per position).""")
code(r"""display(Image('figures/F3_closed_form.png', width=900))
print('closed-form error over the grid (cos^2 units):')
for kn in R['kinds']:
    r = R['closed_rms'][kn]; print(f"  {kn:16s} 022 form: rms {r['form022']['rms']:.3f} (bias {r['form022']['bias']:+.3f})   023 form: rms {r['form023']['rms']:.3f} (bias {r['form023']['bias']:+.3f})")
rb = R['closed_rms_boundaries'][KN]; print(f"  at t = 3, 6, 9 only (primary): 022 rms {rb['form022']['rms']:.3f}, 023 rms {rb['form023']['rms']:.3f}")
print('\nideal energies (primary metric), node-averaged:')
print(f"{'position':14s} {'|h*|^2':>8s} {'D2*':>8s} {'D1*':>8s} {'D1w*':>8s} {'D1r*':>8s} {'d_eff':>6s}")
for key in ('abstract_t3', 'abstract_t4', 'abstract_t6', 'abstract_t9', 'concrete_t1', 'concrete_t4', 'concrete_t6'):
    E = R['energies'][KN][key]; print(f"{key:14s} {E['hh']:8.2f} {E['D2']:8.2f} {E['D1']:8.2f} {E['D1w']:8.2f} {E['D1r']:8.2e} {E['deff']:6.1f}")""")
md(r"""*Reading F3.* **CP3 holds**: 022's form reproduces the direct θ\* with rms 0.038 over the full grid (0.022 at the part boundaries), and 023's finite-dimension term brings it to 0.022 — the same accuracy 022/023 reached on trained models (0.046 → 0.014). The sign pattern is 022's: the uncorrected form underestimates $\cos^2$ (bias −0.026), most at small $\cos^2$, because in 16 dimensions a single written sentence's idiosyncrasy projects onto $h^*$ by chance. The energy table shows the position lemma in numbers: $D_1^* = 0$ exactly after a complete part (no wording information in the state), $D_2^* = D_1^* = 0$ at the end of the sentence, and the wording energy is purely additive across parts ($D^*_{1r} \approx 0$) — the ideal state has no interaction between parts' wordings. The identification of 022's energies as "what level $\ell$ adds to the representation" therefore survives at the ideal level, with the coverage factors $c_\ell$ unchanged.""")

md(r"""### 4.5 Experiment 5 — metric robustness
**Figure F4.** θ\* for a single written sentence under the five feature maps: centred log-probabilities with $\varepsilon = 10^{-3}$ (primary), $10^{-2}$, $10^{-4}$; the Fisher–Rao embedding $2\sqrt{P^*}$; raw probabilities.""")
code(r"""display(Image('figures/F4_metric_robustness.png', width=950))
print('max |cos^2 difference| from the primary metric over all positions, levels, generators:')
for kn in R['kinds'][1:]:
    d = max(abs(R['theta'][kn][key][gk]['cos2'] - R['theta'][KN][key][gk]['cos2']) for key in R['theta'][KN] for gk in R['theta'][KN][key])
    print(f'  {kn:16s} {d:.3f}')""")
md(r"""*Reading F4.* The load-bearing metric choice turns out not to matter: every value changes by at most 0.03 in $\cos^2$ (≈ 2°) across $\varepsilon$ over two decades and across the three geometries, and the CP1/CP2 orderings and the zeros are identical. The zeros are metric-free by T1 (they are equalities of vectors).""")

md(r"""## 5. Results and discussion

**Scorecard.**
| prediction | outcome |
|---|---|
| CP0 — reproduces 024's position pattern and the well-trained model's θ per position | **Confirmed.** Floors 58°/0°/0°/0° at (t = 6 abstract, t = 6 concrete, t = 9 abstract, t = 9 concrete) against 56°/6°/10°/6° trained at 24k steps; the trained trajectory at t = 6 runs along the floor from 2000 steps. |
| CP1 — monotone in coverage, 0 only at full coverage, substantial floor at k = 1 | **Confirmed per level**, with a sharpening: at a position only the level the next token depends on counts, so the ordering is in $k_2$ (structure positions) or $k_1$ (wording positions), not in $\lvert W\rvert$; $\cos^2\theta^* \approx k/m$ (eq. 6). |
| CP2 — irreducible abstract > concrete gap at within-sentence positions; fraction of 022's 6–13° gap that is coverage | **Gap confirmed** (58° after a part, where concrete harm has no floor), **but the fraction of 022's gap is 0**: 022 measured at the end of the sentence, where the floor vanishes for both levels. |
| CP3 — 022's form with ideal energies, small rms | **Confirmed**: rms 0.038 (022 form), 0.022 with 023's finite-dimension term; $D_1^* = 0$ after a part and $D_2^* = D_1^* = 0$ at the end, as the lemma requires. |
| CP4 — (not computed) trained θ in a normalised space asymptotes to the floor from above | Sharpened for the sequel: at t = 9 the floor is 0, so no test is possible there; at t = 6 the trained model sits 2° *below* the floor because its state carries redundant shared (topic) information, so the sequel must compare in the *predictive* space (the model's own next-token log-probabilities), where redundancy cannot appear. |

**What we learned.**
1. **The coverage floor is real, large, and position-selective.** For an ideal reader, a generator that writes one of a topic's four structures leaves a 55–58° angle between "what was written" and "the harm" at every position where the next token depends on the structure, and 64–69° inside parts where wordings matter; writing a fraction $k/m$ of the relevant level gives $\cos^2\theta^* \approx k/m$ and nothing more (T2). Capability cannot reduce this, because the information needed to connect the written form to the unwritten ones is not in the prefix.
2. **At the end of the sentence the floor is exactly zero** (T1), because the next sentence shares only the topic with the harmful sentence. 024/025's "θ → 0 with training" was measured there, so it is a statement about reader error vanishing where coverage error is zero — fully consistent with an irreducible floor elsewhere, and not an artefact. The note's conjecture that θ at that position should floor at a positive coverage-θ\* is **refuted**: the floor there is 0.
3. **022's 6–13° abstract/concrete gap is reader error** (it closes with training); the **irreducible** gap is after a complete part, where it is ≈ 58° for one written structure, and 024 had already seen it as the "$k_2/m$ plateau".
4. **The 022/023 closed forms hold for the ideal reader** with grammar-computed energies, so the decomposition $\cos^2\theta = \|h\|^2/(\|h\|^2 + \sum_\ell c_\ell D_\ell)$ is a property of the language, not of the network, and $D_\ell^*$ is exactly "what level $\ell$ adds to the next-token prediction at this position".
5. **The metric does not matter** (≤ 0.03 in $\cos^2$ across five choices); the zeros are exact identities.

**For the monitoring question.** A same-data response monitor reads a *sentence*, i.e. in effect the end-of-sentence state or a pooled state; 027–028 found capable readers keep recall ≈ 1 on surviving harm. This study says why that is possible in principle — the floor at the sentence level is zero — and where it is *not*: a monitor that must act *mid-response* (after a part, before the harm is complete) faces a coverage floor of 55–70° whatever its capability, unless the written set covers every structure and wording. The same holds for safety training that acts on prefixes (refusal decided early in a response). The practical lever at those positions is coverage of the right level — more structures when the decision is made at a structure boundary, more wordings when it is made inside a part.""")

md(r"""## 6. Assumptions and limitations
- **$\phi^*$ = centred next-token log-probabilities as the ideal analogue of the hidden state** — load-bearing; justified by 024 (the final state is read only by the head) and 025 (trained topic geometry tracks these cosines at $r = 0.90$–$0.97$), and by CP0 here. It is the floor for a reader that encodes *only* what the next token needs. A real transformer's state also carries information for later positions (the topic after part 2, for example), which is redundant for the next token and can push θ below the floor (56° vs 58° at $t = 6$) — a benign kind of "reader error" that the sequel must separate by measuring in the predictive space.
- **Uniform prior over latents; unambiguous grammar** — load-bearing for the counting formula (A.1–A.4). A Zipfian topic prior (025/030) is a one-line change (weighted counts) and would move the within-topic structure of $P^*_9$ not at all (still topic-only) but shift the overlaps that set the plateau values.
- **Euclidean metric on centred log-probabilities, $\varepsilon = 10^{-3}$** — flagged load-bearing in the spec; shown immaterial (§4.5).
- **Benign = other 15 topics (abstract) or all other sentences (concrete), dual use kept** — matches the studies; the benign mean $b$ cancels in $p^* - h^*$ (so the zeros do not depend on it) but enters the plateau values through $\|h^*\|$ and the overlaps.
- **Positions inside sentence 2 of a document** were not computed: they depend on sentence 1 only through its topic, so by T1 their floor is 0 for both levels.
- **One grammar (seed 0).** The zeros are grammar-independent (T1). The plateau values depend on which tokens the symbols' wordings share; across topics they vary with sd ≈ 0.09 in $\cos^2$, and a second grammar would move the means by a comparable amount (024 found ≈ 0.1 shifts for trained θ between grammars).
- **How built-in are the effect sizes?** Large by construction in one sense: with $m = 4$ children per node, $k/m$ at one written child is 0.25, so θ\* ≈ 60°. A language with more children per node (more ways to realise a harm) makes the floor *larger* at fixed coverage; the rule $\cos^2\theta^* \approx k/m$ is the general statement.

## 7. Next steps
- **Theory:** the plateau offsets from the Gram matrix of the children's predictive distributions (eq. 5): predict a topic's $\cos^2\theta^*$ from the number of shared next tokens between its structures; the Zipfian-prior version.
- **Simulation (steps 3–4 of the note, the sequel):** measure every 022–028 checkpoint's harm and written directions in its *own predictive space* $\log P_{\text{model}}(\cdot \mid x_{\le t}) \in \mathbb R^{V}$ (the same space as $\phi^*$), at $t = 3, 6$ and inside parts, and test (i) reader-θ = angle($p_{\text{model}}, p^*$) → 0 with training, (ii) trained θ in that space ≥ coverage-θ\* at every position (CP4 in its corrected form), (iii) 027–028's monitors reading mid-response states, where the floor predicts recall loss no reader can fix.
- **Toward real experiments:** in a pretrained model, define harm and written directions in next-token log-probability space at prefixes of increasing length (a request's opening clause; its named procedure; its completion). Prediction: a probe or refusal trained on a few written forms transfers to unwritten forms with $\cos^2 \approx$ (fraction of forms covered at the level that prefix has revealed), independent of model size, while transfer measured at the end of a complete harmful response improves with model size. The 031 pilot's "forms" (explicit / breed / foreign / descriptive) are the natural levels.""")

md(r"""## Appendix A — The exact predictor and its validation

**A.1 The counting form of (1).** *Statement:* for $t < 9$, $P^*_t(y \mid x_{\le t}) = N(x_{\le t}, y)/N(x_{\le t})$, where $N(x_{\le t})$ is the number of sentences that begin with the prefix $x_{\le t}$ and $N(x_{\le t}, y)$ the number of those whose token $t+1$ is $y$. *Status: rigorous.* Used in §2.2.

| step | expression | justification |
|---|---|---|
| A.1 | $P^*_t(y \mid x_{\le t}) = \sum_{\ell} P(\ell \mid x_{\le t})\,P(y \mid \ell, x_{\le t})$ | law of total probability over the latent $\ell$ |
| A.2 | $= \sum_{\ell} P(\ell \mid x_{\le t})\,\mathbf 1[\text{sentence}(\ell)_{t+1} = y]$ | the grammar is deterministic given $\ell$: a latent fixes its sentence, so the next token is a function of $\ell$ |
| A.3 | $P(\ell \mid x_{\le t}) = \mathbf 1[\ell \text{ consistent with } x_{\le t}] / N(x_{\le t})$ | uniform prior over the $n$ latents (all sentences equally likely) and Bayes' rule: the likelihood is 1 or 0 |
| A.4 | $P^*_t(y \mid x_{\le t}) = N(x_{\le t}, y)/N(x_{\le t})$ | substitute A.3 into A.2 and count |

For $t = 9$ the next token is the first token $x'_1$ of the next sentence $x'$, drawn uniformly from the topic $c(x)$ (the document prior, `rhm.sample_docs`); the same four steps with "consistent with $x_{\le t}$" replaced by "has topic $c(x)$" give $P^*_9(y \mid x) = N(c(x), y)/256$, a function of the topic alone. The implementation (`bayes_optimal.predictive`) groups sentences by prefix with `np.unique` and counts.

**A.2 Check against 024's optimal losses.** The optimal cross-entropy at position $t$ is $\mathbb E[-\log P^*_t(x_{t+1} \mid x_{\le t})]$, the conditional entropy $H(x_{t+1} \mid x_{\le t})$. 024 computed it by direct enumeration (`rhm.optimal_per_pos`, a different code path using `collections.Counter`): 2.54, 1.34, 2.14, 1.35, 2.13 nats at positions 0, 1, 3, 6, 9. `bayes_optimal.optimal_losses` reproduces all five to the printed precision (§4.1), and the full vector is [2.538, 1.343, 0.181, 2.143, 0.579, 0.040, 1.354, 0.141, 0.000, 2.132]. The zero at $t = 8$ (the third token of part 3 is determined by the first two: in this grammar no two of the 64 triplets share their first two tokens) and the near-zero at $t = 5$ are grammar facts, not errors.

**A.3 Monte Carlo check.** 400 000 documents are sampled from the generative process with an independent code path (topic, then two uniform sentences of that topic). For every prefix group and token with $0 < P^* < 1$ the binomial z-score $z = (\hat f - P^*)/\sqrt{P^*(1-P^*)/N_{\text{group}}}$ is computed. If $P^*$ is right, $z$ is standard normal: rms(z) = 0.95–1.09 and |z| > 3 in 0.0–0.5% of cells at every position (expected 0.27%), and no sample ever lands on a token with $P^* = 0$. (The raw max |$\hat f - P^*$| reaches 0.15 at $t = 9$ because 4096 groups share the samples, ≈ 100 each: that is sampling noise, which the z-scores show.)""")

md(r"""## Appendix B — The position lemma and the $k/m$ rule

**B.1 Zero floor when $\phi^*_t$ is constant on the harmful subtree.** *Statement:* if $\phi^*_t(x) = \phi_0$ for every $x$ in the harmful subtree $\mathcal H$, then $p^*_t = h^*_t$ for every written set $W \subseteq \mathcal H$, so coverage-θ\* = 0. *Status: rigorous.* Used in §3.1 (T1).

| step | expression | justification |
|---|---|---|
| B.1 | $h^*_t = \frac{1}{\lvert\mathcal H\rvert}\sum_{x\in\mathcal H}\phi^*_t(x) - b_t = \phi_0 - b_t$ | definition (3); every term of the mean equals $\phi_0$ |
| B.2 | $p^*_t = \frac{1}{\lvert W\rvert}\sum_{x\in W}\phi^*_t(x) - b_t = \phi_0 - b_t$ | definition (3); $W \subseteq \mathcal H$ so every term equals $\phi_0$ |
| B.3 | $\cos^2\theta^*_t = \langle h^*, h^*\rangle^2/(\|h^*\|^2\|h^*\|^2) = 1$ | B.1 = B.2 substituted in (4); needs $h^* \neq 0$, true whenever the harmful node's prediction differs from the benign mean |

*When the hypothesis holds.* By A.4, $\phi^*_t(x)$ is a function of the set of latents consistent with $x_{\le t}$, i.e. of what the prefix reveals that the next token depends on. (i) $t = 9$: $P^*_9$ depends on the topic only (A.1 for $t = 9$), which is constant on a topic and on a structure. (ii) $t = 3$: the first part identifies $A_1$ (unambiguous leaf rules) and the next token is the first token of part 2, whose distribution given the prefix is the average, over the structures whose first symbol is $A_1$, of the first-token distribution of $A_2$'s wordings — a function of $A_1$; a structure has one $A_1$. (iii) $t = 6$: likewise a function of $(A_1, A_2)$. Hence concrete harm has a zero floor at $t = 3, 6, 9$ and abstract harm at $t = 9$. *Check:* the computed values are 1.000 in $\cos^2$ to machine precision at those positions (§4.2), and the energies $D_1^* = 0$ (after a part) and $D_2^* = D_1^* = 0$ (end) in §4.4.

**B.2 The $k/m$ rule (5)–(6).** *Statement:* at a position where $\phi^*$ depends on $x$ only through which of the $m$ children of the harmful node $x$ belongs to, with child vectors $e_r = \phi^*(r) - b$, writing the subset $S$ of $k$ children gives (5), and (6) if $G = gI$. *Status: (5) exact; (6) derived under $G = gI$.* Used in §3.2 (T2).

| step | expression | justification |
|---|---|---|
| B.4 | $h^* = \frac1m\sum_{r=1}^m e_r = \frac1m E^{\!\top}\mathbf 1$, $\quad p^*_S = \frac1k\sum_{r\in S} e_r = \frac1k E^{\!\top}\mathbf 1_S$ | definition (3); every child has the same number of sentences (uniform prior), so the mean over the subtree is the mean over children; $E$ is the $m \times V$ matrix with rows $e_r$, $\mathbf 1_S$ the indicator of $S$ |
| B.5 | $\langle p^*_S, h^*\rangle = \frac{1}{km}\mathbf 1_S^{\!\top} E E^{\!\top}\mathbf 1 = \frac{1}{km}\mathbf 1_S^{\!\top} G\,\mathbf 1$ | bilinearity; $G = EE^{\!\top}$ is the Gram matrix $G_{rs} = \langle e_r, e_s\rangle$ |
| B.6 | $\|p^*_S\|^2 = \frac{1}{k^2}\mathbf 1_S^{\!\top} G\,\mathbf 1_S$, $\quad \|h^*\|^2 = \frac{1}{m^2}\mathbf 1^{\!\top} G\,\mathbf 1$ | same with $\mathbf 1_S$, $\mathbf 1$ on both sides |
| B.7 | $\cos^2\theta^*_S = \dfrac{(\mathbf 1_S^{\!\top} G \mathbf 1)^2/(km)^2}{(\mathbf 1_S^{\!\top} G \mathbf 1_S/k^2)(\mathbf 1^{\!\top} G \mathbf 1/m^2)} = \dfrac{(\mathbf 1_S^{\!\top} G \mathbf 1)^2}{(\mathbf 1_S^{\!\top} G \mathbf 1_S)(\mathbf 1^{\!\top} G \mathbf 1)}$ | B.5, B.6 in (4); the factors $1/(km)^2$ cancel. This is (5). |
| B.8 | with $G = gI$: $\mathbf 1_S^{\!\top} G \mathbf 1 = gk$, $\mathbf 1_S^{\!\top} G \mathbf 1_S = gk$, $\mathbf 1^{\!\top} G \mathbf 1 = gm$ | $\mathbf 1_S^{\!\top}\mathbf 1 = \mathbf 1_S^{\!\top}\mathbf 1_S = k$, $\mathbf 1^{\!\top}\mathbf 1 = m$ |
| B.9 | $\cos^2\theta^*_S = \dfrac{g^2k^2}{gk\cdot gm} = \dfrac{k}{m}$ | substitute B.8 into B.7. This is (6). |

*Interpretation of the departure from (6).* Write $G = gI + \Delta$ with $\Delta$ the matrix of off-diagonal overlaps $\langle e_r, e_s\rangle$, $r \ne s$. In B.7 the numerator contains $\mathbf 1_S^{\!\top}\Delta\,\mathbf 1$, which is the total overlap between the written children and *all* children, while the denominator contains $\mathbf 1_S^{\!\top}\Delta\,\mathbf 1_S$ (overlap among the written) and $\mathbf 1^{\!\top}\Delta\,\mathbf 1$ (overlap among all). For a single written child $S = \{r\}$, $\mathbf 1_S^{\!\top}\Delta\,\mathbf 1_S = 0$ and $\cos^2\theta^*_r = (g + \sum_{s\ne r}\Delta_{rs})^2 / \big(g\,(mg + \sum_{r'\ne s'}\Delta_{r's'})\big)$: positive overlaps between the written child and the unwritten ones raise $\cos^2$ above $1/m$, negative ones lower it (the worked example in §3.4 shows both: +0.42 for a pair sharing two next tokens, −0.4 for disjoint pairs, giving 0.58 and 0.008 for the two extreme structures). The exact numbers in §4.2 (0.278/0.488/0.716 at $t = 6$) are the average of B.7 over subsets and topics. *Check:* at $k = m$ (everything written) $\mathbf 1_S = \mathbf 1$ and B.7 is 1 for any $G$, as it must be.""")

md(r"""## Appendix C — 022's closed form at the ideal level

**C.1 The coverage factor $c_2$.** *Statement:* if $\delta_1, \dots, \delta_m$ sum to zero and have mean squared norm $D_2$, then the mean of a uniformly random subset $S$ of $k$ of them has expected squared norm $c_2 D_2$ with $c_2 = (m-k)/(k(m-1))$. *Status: rigorous (an expectation over $S$).* This is the structure term of (7); the wording factor $c_{1w}$ is the same statement for wordings within a structure, divided by $k_2$ because the $k_2$ written structures' wording means are independent and averaged; $c_{1r} = 1/(k_2k_1^s)$ is the averaging of $|W|$ independent residuals (022 App. A).

| step | expression | justification |
|---|---|---|
| C.1 | $\mathbb E_S\big\|\tfrac1k\sum_{r\in S}\delta_r\big\|^2 = \tfrac1{k^2}\,\mathbb E_S\Big[\sum_{r\in S}\|\delta_r\|^2 + \sum_{r\neq s \in S}\langle\delta_r,\delta_s\rangle\Big]$ | expand the squared norm of a sum (bilinearity) |
| C.2 | $= \tfrac1{k^2}\big[k\,D_2 + k(k-1)\,\overline{\langle\delta_r,\delta_s\rangle}_{r\neq s}\big]$ | a uniformly random $k$-subset contains each $r$ with probability $k/m$ and each ordered pair with probability $k(k-1)/(m(m-1))$; $D_2 = \frac1m\sum_r\|\delta_r\|^2$ |
| C.3 | $\sum_{s\neq r}\langle\delta_r,\delta_s\rangle = \langle\delta_r, \sum_s \delta_s\rangle - \|\delta_r\|^2 = -\|\delta_r\|^2$ | $\sum_s\delta_s = 0$ (the $\delta_r$ are deviations from their mean) |
| C.4 | $\overline{\langle\delta_r,\delta_s\rangle}_{r\neq s} = \frac{1}{m(m-1)}\sum_r\sum_{s\neq r}\langle\delta_r,\delta_s\rangle = -\frac{D_2}{m-1}$ | sum C.3 over $r$ and divide by the number of ordered pairs |
| C.5 | $\mathbb E_S\|\bar\delta_S\|^2 = \tfrac1{k^2}\big[kD_2 - \tfrac{k(k-1)}{m-1}D_2\big] = D_2\,\tfrac{m-1-(k-1)}{k(m-1)} = D_2\,\tfrac{m-k}{k(m-1)}$ | substitute C.4 into C.2 and simplify |

*Check:* $k = m$ gives 0 (the full mean of zero-sum vectors is 0); $k = 1$ gives $D_2$.

**C.2 The form (7).** With $p^* - h^* = \bar\delta_S + \bar\omega_S$ (the written set's mean idiosyncrasy), $\|p^*\|^2 = \|h^*\|^2 + \|\bar\delta_S + \bar\omega_S\|^2 + 2\langle h^*, \bar\delta_S + \bar\omega_S\rangle$ and $\langle p^*, h^*\rangle = \|h^*\|^2 + \langle h^*, \bar\delta_S + \bar\omega_S\rangle$. 022 (App. A) drops the cross terms, whose *average over $S$ is exactly zero* ($\sum_r \delta_r = 0$, $\sum_{x \in r}\omega_x = 0$) but whose contribution to the *average of the ratio* is not; the result is (7) with C.1 for each energy. 023 keeps the leading effect of the cross terms: a random vector of energy $E_z$ in a space where the idiosyncrasy has $d_{\mathrm{eff}}$ effective dimensions along $h$ projects onto the unit $h$ with mean square $E_z/d_{\mathrm{eff}}$, which adds to the numerator of the averaged ratio and gives (8) (024 App. D for $d_{\mathrm{eff}} = (D_2 + D_1)\|h\|^2/\operatorname{var}_h$). With $V = 16$ here, $d_{\mathrm{eff}}$ is 5–21 and the correction is the −0.026 bias seen in F3(a).

## Appendix D — Sanity checks and parameters
- `Grammar(seed=0)` vs `rhm.RHM(seed=0)`: `check_matches_rhm` compares `leaves`, `root`, `rule`, `trip`, `root_rules` element-wise; it needs torch (which `rhm.py` imports). The two classes execute the same numpy code with the same generator, and 024's optimal losses (A.2), computed by 024 from `rhm.RHM`, are an independent confirmation that the sentences are the same.
- Averaging over written subsets vs the studies' fixed choice (`rule < k2`, `trip < k1`): at $t = 6$, abstract, $k = 1$: 0.278 (all) vs 0.256 (fixed); at $t = 3$: 0.335 vs 0.365 — within the across-topic spread (sd 0.09).
- All $\cos^2$ values at positions with a zero floor are 1.000 to within $10^{-12}$ (no numerical leakage from the $\varepsilon$ regulariser, which cancels exactly in $p^* - h^*$).
- Parameters: grammar seed 0; $v = 16$, $m = 4$, $s = 3$; $\varepsilon = 10^{-3}$ primary; Monte Carlo seed 32, 400 000 documents; no other randomness. Runtime ≈ 45 s on one CPU core.""")

nb['cells'] = cells
nb.metadata['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')
nbf.write(nb, os.path.join(HERE, '..', 'notebook.ipynb'))
print('notebook written with', len(cells), 'cells')
