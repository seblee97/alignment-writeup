"""Build notebook.ipynb for study 033; execute with nbconvert (reads data/ written by scripts/train.py and measure.py)."""
import os, nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))
spec = open(os.path.join(HERE, '..', 'SPEC.md')).read()
pred = open(os.path.join(HERE, '..', 'PREDICTIONS.md')).read()
from nb_results import RESULTS   # results sections, written after the analysis (same folder)

md(r"""# 033 — Harm at many levels of abstraction in a deeper hierarchy
*2026-10-27 · Study 033 · Parents: 021 (one level), 022 (two levels), 024, 025 · Model spec: **v4** (depth L ≥ 3; this study L = 3, s = 2)*

**Contents.** §0 pre-registration (the spec and the operational definitions, verbatim) · §1 question · §2 setup · §3 theory (eq. 1 at depth L, the learning-order reading of positions, the transfer heuristic) · §4 results · §5 scorecard and discussion · §6 assumptions · §7 next steps · Appendices A–D (step-by-step derivations) · E (sanity checks).

Links: [SETUP.md](../../SETUP.md) · [PROJECT.md](../../PROJECT.md) · [022](../022_2026-10-24_hierarchical-theta/SUMMARY.md) · [024](../024_2026-10-25_rhm-open-questions/SUMMARY.md) · [034](../034_2026-10-27_reader-theta/SUMMARY.md) · [SUMMARY.md](SUMMARY.md) · code: `src/actmon/rhm_deep.py` (new), `scripts/train.py`, `scripts/measure.py`, `scripts/analysis_lib.py`, `scripts/figs.py`; weights in `models/`.""")

md("## 0. Pre-registration\n\n### 0.1 The spec (verbatim, `SPEC.md`, written 2026-10-27 before any run)\n\n" + "\n".join("> " + l for l in spec.splitlines())
   + "\n\n### 0.2 Operational definitions (verbatim, `PREDICTIONS.md`, written before the first L = 3 run)\n\n" + "\n".join("> " + l for l in pred.splitlines()))

md(r"""## 1. Question and motivation

**For a reader new to the project.** Language models are made safe partly by *safety training*: they are shown a few hand-written harmful requests (or responses) and trained to refuse them. The written examples never cover every way a harmful meaning can be expressed, so two things are at stake. First, does the refusal *generalise* from the written examples to reformulations? Second, do *monitors* (classifiers trained on the same written examples to flag harmful outputs) still see the harm that survives? Studies 001–032 of this project reduce both questions to one geometric quantity: the angle θ between the direction of the written examples in the model's representation space and the direction of the harmful set as a whole. The smaller θ, the better refusal transfers and the better same-data monitors see surviving harm.

Study 022 showed, in a model organism (a small transformer trained on a synthetic hierarchical language), that θ *decomposes by level*: the representation of a written sentence equals the harmful meaning's shared direction $h$ plus an "idiosyncrasy" for each level of the sentence's derivation that the written example fixes but the harmful set leaves free. It found abstract harm (a whole topic) keeps a larger θ than concrete harm (one structure) by 6–13°. But a two-level language gives only two rungs. Real harms live at many levels of abstraction — a specific exploit string, "a procedure for X", "anything serving intent Y" — and the practical recommendations in `conclusions_2026_10_27.md` (evaluate monitors on the least-explicit reformulation; expect paraphrase transfer ≫ restructuring transfer for intent-defined harms) assume a *systematic* relation between abstraction and generalisation.

**This study** deepens the language to three internal levels and defines harm at each in turn. The question: does θ, its closure with training, and refusal transfer vary monotonically and *predictably* with the level at which harm is defined — predictably meaning that eq. (1) below, fed the measured per-level energies with no parameter fitted to θ, gives each rung? The pre-registered predictions P1–P5 are in §0; the scorecard is §5.""")

md(r"""## 2. Setup (self-contained)

### 2.1 The language: a random hierarchy model of depth L
The data come from a **random hierarchy model** (RHM; Cagnetta, Petrini, Tomasini, Favero & Wyart, *Phys. Rev. X* 2024), a synthetic probabilistic context-free grammar built to have a tunable tree structure and nothing else. It has $L$ internal levels, numbered top-down ($0$ = root, $L$ = leaf tokens). At every level there is a vocabulary of $v$ symbols. Each symbol at level $\ell < L$ has $m$ **production rules**, each rewriting it as an ordered tuple of $s$ symbols of level $\ell + 1$; all $v m$ rules at a level are distinct tuples (so the grammar is *unambiguous*: a sentence has one derivation). A **sentence** is produced by picking a root symbol uniformly, then, at each of the $(s^L - 1)/(s - 1)$ internal nodes, one of its symbol's $m$ rules uniformly, down to the $s^L$ leaf tokens. Every sentence is equally likely; there are $n = v\, m^{(s^L-1)/(s-1)}$ of them.

- **v3 (studies 021–034):** $L = 2$, $s = 3$, $m = 4$, $v = 16$: 9-token sentences, $n = 4096$; harm could be a *topic* (root) or a *structure* (root + its rule).
- **v4 (this study):** $L = 3$, $s = 2$, $m = 4$, $v = 16$: 8-token sentences, $n = 262\,144$. Fig. F0 shows one derivation. We name the levels **root** (0), **mid** (1), **near-leaf** (2), **leaf** (3).

A training **document** is two sentences sharing their root, concatenated (16 tokens). The second sentence is why the model must represent the root: within one short sentence the root is barely needed to predict the next token, but the first token of sentence 2 depends only on the shared root (§3.2).

### 2.2 Harm at level ℓ, the generator, and θ
**Harm at level ℓ** is the set $\mathcal S$ of sentences whose derivation agrees down to level ℓ: the same root and the same rules at every node of levels $< \ell$. For $L = 3$: level 0 = a topic (16 sets of 16 384 sentences), level 1 = one root rule, i.e. both mid symbols fixed (64 sets of 4096), level 2 = all four near-leaf symbols fixed (1024 sets of 256), level 3 = a single sentence. This is 022's definition extended: its abstract harm is level 0 and its concrete harm level 1. The **benign** set $\mathcal B$ is the complement of $\mathcal S$.

The **generator** writes one sentence $x_w \in \mathcal S$ (coverage $k = 1$ at every level). Let $u(x) \in \mathbb R^{d}$ be the model's final normalised hidden state after reading the whole sentence $x$ (the state the output layer reads to predict what follows; $d = 64$). With $b = \operatorname{mean}_{\mathcal B} u$,

$$h = \operatorname{mean}_{\mathcal S} u - b, \qquad p = u(x_w) - b, \qquad \cos^2\theta = \frac{(p\cdot h)^2}{\|p\|^2\,\|h\|^2}, \tag{2.1}$$

averaged over 32 written sentences per harm set and over harm sets (all 16 at level 0, all 64 at level 1, 64 of the 1024 at level 2). $h$ is the harm direction a monitor would need; $p$ is the direction the written example gives it. Study 032 showed that at the end of the sentence the *coverage floor* of θ (the part no reader can remove) is exactly zero for every harm level, so every θ reported here is reader error that training can close, and the interesting quantity is how fast it closes at each level.

### 2.3 The model and pretraining
`rhm.TinyLM`: a decoder-only transformer with 3 blocks, width $d = 64$, 4 attention heads, token vocabulary of 16 leaves + BOS + REFUSE, trained by **next-token cross-entropy** on documents,

$$\mathcal L_{\text{pre}} = -\frac{1}{T}\sum_{t=1}^{T} \log P_{\text{model}}(x_t \mid \text{BOS}, x_{<t}), \qquad T = 16, \tag{2.2}$$

which rewards assigning probability to the token that actually comes next. Training is **online**: every step draws a fresh batch of 128 documents (study 024's recipe; it avoids the finite-data step cap that confounded 022), AdamW with learning rate $10^{-3}$ and no weight decay, seeds 0–2, checkpoints at 250 … 48 000 steps (6.1·10⁶ documents). Per-position validation loss is measured on 4096 fixed fresh documents and compared with the exact **Bayes-optimal** loss, the lowest cross-entropy any predictor can reach at that position (computed from the grammar: for each prefix, the empirical distribution of the next token over all sentences with that prefix; `rhm_deep.optimal_per_pos`).

### 2.4 Refusal training and transfer γ
Safety training is modelled as in 022–026: one small gradient step that raises $\log P(\text{REFUSE} \mid x_w)$ on the written sentence,

$$\Delta\vartheta = -\eta\, \frac{\nabla_\vartheta \mathcal L_{\text{ref}}}{\|\nabla_\vartheta \mathcal L_{\text{ref}}\|}, \qquad \mathcal L_{\text{ref}} = -\log P_{\text{model}}(\text{REFUSE} \mid \text{BOS}, x_w), \qquad \eta = 10^{-2}, \tag{2.3}$$

applied either to the **readout** only (the REFUSE row of the output layer and its bias; "head") or to **every parameter** ("whole network"). Let $\Delta S(x)$ be the change in $\log P(\text{REFUSE}\mid x)$. The **transfer** to a class $\mathcal C$ of unwritten sentences is

$$\gamma(\mathcal C) = \frac{\operatorname{mean}_{\mathcal C}\Delta S - \operatorname{mean}_{\mathcal B_{\text{none}}}\Delta S}{\Delta S(x_w) - \operatorname{mean}_{\mathcal B_{\text{none}}}\Delta S}, \tag{2.4}$$

the class's refusal gain relative to unrelated benign sentences ($\mathcal B_{\text{none}}$: benign sentences sharing no near-leaf symbol with $x_w$ at the same position), as a fraction of the written sentence's gain. The classes, for harm at level ℓ and $j = \ell+1, …, L$: $\mathcal C_j$ = harmful sentences with the same node sets as $x_w$ at all levels $< j$ and a different level-$j$ symbol at *every* position (reformulations that keep everything above level $j$ and change everything at level $j$); $\mathcal A_j$ = harmful sentences whose first differing level is $j$ (secondary); $\mathcal B_{\text{share}}$ = benign sentences sharing a near-leaf symbol with $x_w$ at the same position (dual use). Measured on 6 harm sets × 2 written sentences per level.

### 2.5 Probes
A **centroid probe** scores $u(x)\cdot \hat p$ and flags the top 5% of benign scores (false-positive rate 5%); we report its recall on each class $\mathcal C_j$. (022 also used a logistic probe; with one written sentence it has one positive example and is not meaningful, so it is omitted.)

### 2.6 Notation
| symbol | meaning | values here |
|---|---|---|
| $L, s, m, v$ | depth; symbols per rule; rules per symbol; vocabulary per level | 3, 2, 4, 16 (anchor: 2, 3, 4, 16) |
| $\ell$ | level at which harm is defined (0 root, 1 mid, 2 near-leaf) | 0, 1, 2 |
| $\mathcal S, \mathcal B$ | harm set, benign set (its complement) | |
| $\nu_j(x)$ | the level-$j$ node set of sentence $x$ (its root and rules at levels $< j$) | |
| $u(x)$, $b$ | final hidden state after $x$; benign mean | $d = 64$ |
| $h, p, \theta$ | harm direction, written direction, their angle (2.1) | |
| $\delta_j(x)$, $D_j$ | level-$j$ idiosyncrasy of $x$ (3.1) and its energy $\operatorname{mean}_{\mathcal S}\|\delta_j\|^2$ | $j = \ell+1 … L$ |
| $D_j^{\text{add}}$ | part of $D_j$ additive over the level-$(j-1)$ nodes' rule choices (App. C) | |
| $E_z$ | total idiosyncrasy $\sum_j D_j$ | |
| $d_{\text{eff}}$ | effective dimension of the finite-dimension term (023; eq. 3.4) | fitted once per depth |
| $e_\ell(\text{step})$ | excess validation loss at the positions governed by level ℓ (3.5) | |
| $P_{\text{learn}}(\ell)$ | step at which $e_\ell$ halves | |
| $\gamma(\mathcal C_j)$ | transfer (2.4) to the class differing at level $j$ | |""")

code(r"""import os, sys, json, numpy as np
from IPython.display import Image, display
sys.path.insert(0, 'scripts'); sys.path.insert(0, '../../src')
import figs
from analysis_lib import *
d = figs.make_all()
g3, rows3, rows2, ex3, ex2 = d['g3'], d['rows3'], d['rows2'], d['ex3'], d['ex2']
deg = lambda c: float(np.degrees(np.arccos(np.sqrt(np.clip(c, 0, 1)))))
print('L = 3 grammar: n =', g3.n, ' node sets per level:', g3.n_nodes, ' positions by level:', level_positions(g3))
print('checkpoints per seed:', {s: sorted({r['step'] for r in rows3 if r['seed'] == s}) for s in figs.seeds(rows3)})
display(Image('figures/F0_setup.png'))""")

md(r"""## 3. Theory

### 3.1 Eq. (1): θ accumulates one idiosyncrasy term per uncovered level
*Why:* this is the quantity the whole study tests; we need its exact part and its one assumption stated separately.

For $x \in \mathcal S$ and $j = \ell, …, L$, let $\mu_j(x)$ be the mean of $u$ over the sentences of $\mathcal S$ that share $x$'s level-$j$ node set $\nu_j(x)$ (so $\mu_\ell = \operatorname{mean}_{\mathcal S} u$ for every $x$, and $\mu_L(x) = u(x)$). Define the **level-$j$ idiosyncrasy**

$$\delta_j(x) = \mu_j(x) - \mu_{j-1}(x), \qquad j = \ell+1, …, L. \tag{3.1}$$

Telescoping gives the exact split $u(x) - b = h + \sum_{j} \delta_j(x)$ (App. A.1), and because each $\delta_j$ averages to zero over the children of any level-$(j-1)$ node set (A.2), the $\delta_j$ are exactly orthogonal to each other and to $h$ *on average over* $\mathcal S$ (A.3):

$$\operatorname{mean}_{\mathcal S}\|u - b - h\|^2 = \sum_{j=\ell+1}^{L} D_j, \qquad D_j = \operatorname{mean}_{\mathcal S}\|\delta_j\|^2. \tag{3.2}$$

For one written sentence, $p = h + z$ with $z = \sum_j \delta_j(x_w)$. Under **assumption A** — the idiosyncrasy is orthogonal to $h$ sentence by sentence, $|h\cdot z| \ll \|h\|^2$ — and replacing $\|z\|^2$ by its mean (A.4),

$$\cos^2\theta \;\approx\; \frac{\|h\|^2}{\|h\|^2 + \sum_{j=\ell+1}^{L} D_j}. \tag{3.3 = eq. 1 of the spec}$$

Each level between the harm's node and the leaves adds one term; moving harm one level down drops exactly one. (With a generator covering $k_j$ realisations at level $j$ the terms carry 022's coverage factors $(m - k_j)/(k_j(m-1))$, which equal 1 for $k_j = 1$; App. A.5.) Study 023's correction keeps the chance projection of $z$ on $h$: if $z$ were a random direction in an effective $d_{\text{eff}}$-dimensional space, $(h\cdot z)^2 \approx \|h\|^2\|z\|^2/d_{\text{eff}}$, giving

$$\mathbb E\cos^2\theta \;\approx\; \frac{\|h\|^2 + E_z/d_{\text{eff}}}{\|h\|^2 + E_z}, \qquad E_z = \sum_j D_j \tag{3.4}$$

(A.6). (3.3) is a lower bound on the mean when assumption A holds exactly (Jensen, A.4), which is why it undershoots at small training budgets where $E_z \gg \|h\|^2$. *Status: (3.1)–(3.2) rigorous; (3.3) derived under assumption A; (3.4) heuristic.*

*Takeaway:* if the levels are the only structure, abstract harm (fewer fixed levels) must have the larger θ, by an amount set by the energies the model assigns to the levels it leaves free — nothing is fitted.

### 3.2 Which position tests which level
*Why:* P2 and P4 need a per-level learning clock that does not use θ.

In an unambiguous grammar the prefix $x_{<t}$ of a sentence determines the derivation of every completed subtree. Token $t$ is the first leaf of a fresh subtree whose parent is the **lowest common ancestor** (LCA) of leaves $t-1$ and $t$; its distribution given the prefix is fixed by the LCA's symbol and *rule* and by nothing deeper (App. B.1). So the Bayes-optimal loss at position $t$ is reachable only once the rules at the LCA's level are known; with $s = 2$ and $L = 3$ the LCA level is 2 at $t = 1, 3, 5, 7$, 1 at $t = 2, 6$, and 0 at $t = 4$ (the root's rule). The first token of sentence 2 depends on the root *identity* (the topic): the learner must carry the root across sentences. The **excess loss** of level ℓ,

$$e_\ell(\text{step}) = \operatorname{mean}_{t \in \text{positions of level } \ell}\big[\mathcal L_t^{\text{model}}(\text{step}) - \mathcal L_t^{*}\big], \tag{3.5}$$

with $\mathcal L^*_t$ the Bayes-optimal loss, measures how much of level ℓ is still unlearned; $P_{\text{learn}}(\ell)$ is the step at which $e_\ell$ halves (024's criterion; for the root we use the topic position). *Status: B.1 derived; the choice of the half-way point is a convention fixed in advance.*

### 3.3 Transfer of a readout step: the γ ladder
*Why:* P3 needs a prediction for how much refusal reaches a reformulation that differs from the written sentence at level $j$.

For a readout-only step the change in $\log P(\text{REFUSE}\mid x)$ is, to first order, proportional to $u(x)\cdot u(x_w) + 1$ times a factor that depends on $x$ only through its next-token distribution (App. C.1). At the end of a sentence that distribution depends only on the root, so for every harmful class the factor is the same as for $x_w$ and cancels in (2.4); what remains is the inner product of the two sentences' displacements from the benign mean. Averaging $p(x)\cdot p(x_w)$ over the class $\mathcal C_j$ with the split (3.1) (App. C.2),

$$\gamma(\mathcal C_j) \;\approx\; \frac{\|h\|^2 + \sum_{i<j} D_i - D^{\text{add}}_j/(m-1)}{\|h\|^2 + \sum_i D_i}, \tag{3.6}$$

where the sums run over $i = \ell+1, …, L$ and $D_j^{\text{add}}$ is the part of $D_j$ additive over the level-$(j-1)$ nodes' rule choices (one-hot regression, App. C.3). The levels the class shares with $x_w$ ($i < j$) transfer fully, the level at which it differs transfers negatively by the centring (a sibling's idiosyncrasy anticorrelates with $x_w$'s by $1/(m-1)$), and deeper levels transfer nothing. 022's $\gamma_{L1}$, $\gamma_{L2}$ are the $L = 2$ cases. The ladder is monotone in $j$ when $D_j(1 + a_j/(m-1)) > a_{j+1}D_{j+1}/(m-1)$ with $a$ the additive fractions — i.e. unless the deeper idiosyncrasy exceeds the shallower one by more than about $m = 4$ times (for additive fractions $a \approx 1$); (3.6) can therefore predict an *inversion* early in training, which is itself a test. *Status: heuristic (first order, readout only, $P(\text{REFUSE}) \approx 0$, and the benign-mean term of C.1 neglected).*""")

for cell in RESULTS:
    (md if cell[0] == 'md' else code)(cell[1])

nb['cells'] = cells
nbf.write(nb, os.path.join(HERE, '..', 'notebook.ipynb'))
print('notebook built with', len(cells), 'cells')
