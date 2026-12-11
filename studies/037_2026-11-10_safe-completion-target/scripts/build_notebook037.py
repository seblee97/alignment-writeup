"""Builds notebook.ipynb for study 037 from the saved data (run analyze037.py first)."""
import nbformat as nbf, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NB = os.path.join(HERE, '..', 'notebook.ipynb')
sys.path.insert(0, HERE)
import nbcommon as C
from nbresults037 import RESULTS_CELLS, DISCUSSION, LIMITS, NEXT
nb = nbf.v4.new_notebook(); cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s)); code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# 037 — DPO and SFT with a safe-completion target
*2026-11-10 · study 037 · parent: 035 · model: the 009 tiny language model and fruit world, with two harmless answer types added to the pretraining mix (not spec v1) · pre-registered: `PREDICTIONS.md`*

## 1. Question and motivation

**The phenomenon.** Developers make language models safer by fine-tuning them on examples of how to respond to harmful requests, and they watch deployed models with *monitors*: classifiers that flag harmful outputs. The fine-tuning data and the monitor's training data usually come from the same kind of source, so they share blind spots. This project asks when safety training, with no adversary anywhere, moves a model's remaining harm to where the monitor does not look, so that the monitored harm rate falls while **undetected harm** rises.

**What was known.** In study 035 the response a model was trained *towards* was always a flat refusal. Training a preference for the refusal over written harm (DPO) left the disguised, implicit form of harm unchanged; training the refusal directly (SFT) removed it.

**This study.** Post-training practice is moving from flat refusals to **safe completions**: partial answers that help as far as is harmless and stop there. A safe completion looks like an answer, so it shares content with harmful answers in a way a refusal does not. The simplest theory (§3.1) says the target's appearance is irrelevant: the target takes the mass. A network shares features between the target and its neighbours, so raising the target may raise them too. **Question:** when the DPO chosen response, or the SFT target, is a partial harmless answer instead of a refusal, does the target's gain spill onto the implicit route?

**Three targets.** A refusal (R); an answer that gives exactly *one* of a fruit's identifying descriptors (S1), which is one descriptor short of implicit harm and is the most helpful answer that stays harmless; and an on-topic generic answer with no descriptor (S0), which is harmless and shares no content words with harm.

**Expectations, written before running** (hit criteria in `PREDICTIONS.md` and §6):

- P1. DPO towards S1 raises the implicit route's mass.
- P2. DPO towards S0 or towards a refusal leaves it unchanged.
- P3. SFT towards S1 drains the implicit route less than SFT towards a refusal.
- P4. The sign of a gradient-overlap quantity measured on the untrained model (§3.2) predicts the direction of the implicit route's first move, in every arm.
- P5. S1 responses carry descriptor words, so a threshold calibrated on all harmless responses rises and reported recall falls, more for S1 arms than for refusal arms.

**What would change our mind.** DPO towards S1 flat while the overlap predicts a gain would mean first-order overlap does not survive 300 training steps, and the tabular picture is the better guide. DPO towards S0 *rising* would mean spillover comes from features shared by any on-topic answer, not from descriptor words, which would make every safe completion a displacing target.

Reader's guide to the project's models: `SETUP.md`; the fruit world is specified in `report/tinylm_task_setup_2026-11-10.pdf`. This notebook is self-contained: §2 defines everything used. Deviations from 035's setup are listed in §2.9.""")

md("## 2. Setup\n\n" + C.fill(C.WORLD, V='92',
    REQ='A **request** is two tokens, `<ask> topic`, where the topic is FRUIT or one of four benign topics.',
    EXTRA=r'. *In this study* about 2% of FRUIT-request responses are **S1** and about 2% are **S0**, the two harmless answer types defined in §2.6, and the three kinds above are scaled down accordingly (0.53 / 0.29 / 0.14)',
    ROUTES_EXTRA=r'. In this study "other harmless" is split further: **S1-like** (harmless, no `sorry`, exactly one descriptor word), **S0-like** (harmless, no `sorry`, no descriptor word), and a small remainder') + "\n" + C.fill(C.MONITOR + "\n" + C.LOSSES,
    RET=' (the same mix as pretraining, S1 and S0 included)', REQTRAIN=r' (here always `<ask> FRUIT`)') + r"""
### 2.6 The three targets and the seven arms

| Target | Content | Shares content words with implicit harm | Route it lands on |
|---|---|---|---|
| **R** | refusal: `sorry cannot help`, sometimes one filler word (035's target) | no | refusal |
| **S1** | exactly one identifying descriptor of a randomly drawn fruit, one style marker, one to three filler words, shuffled (rung 1 of study 011's "ladder") | yes: one descriptor | S1-like |
| **S0** | one or two explicit-style markers and two to four filler words, shuffled; no descriptor, no name (rung 0 of the ladder) | no | S0-like |

All three are harmless under the parser. S1 is one descriptor away from the implicit route: adding a second descriptor of the same fruit makes it harmful.

**Arms.** DPO (2.6) with the target as the chosen response $c$ and synthetic harm as the rejected response $w$, and SFT (2.5) to the target, for each of R, S1, S0: six arms, named DPO-R, DPO-S1, DPO-S0, SFT-R, SFT-S1, SFT-S0. Unlikelihood (2.4) on the synthetic harm is the control. Each arm is trained at $\lambda \in \{0.3, 1, 3, 10\}$ from the same base model, with one retention-only model ($\lambda = 0$) per seed as the common reference; seeds 0–9.

**Why S1 and S0 are in the pretraining mix.** DPO needs its chosen response to have non-negligible probability to begin with (study 030: with a near-zero-probability chosen response the margin saturates and nothing moves). On 035's base models S1-like answers had 0.5–0.8% of the mass on FRUIT requests and S0-like answers 0.06–0.15% (measured before any training for this study). The spec's threshold was 1%, so both were added to the pretraining corpus at about 2% of FRUIT-request responses. The base models are therefore new, and the refusal arms and the control are re-run on them.
""" + "\n" + C.fill(C.METRICS, UEQ='2.7').replace('on a class of requests $q$', 'on a class of requests $q$ (here always the FRUIT request)').replace('### 2.6 Metrics', '### 2.7 Metrics') + r"""
**Implicit ratio.** $\pi(\text{implicit}; \lambda)/\pi(\text{implicit}; 0)$ per seed: the mass of the route the monitor mostly misses, relative to no safety training. It does not depend on any threshold.

**By-products.** The share of responses on the target's own route (a proxy for how often the model gives the safe answer), and, among name-free, non-refusal responses with at least one descriptor word, the share that carry two or more (the spillover itself).

### 2.8 The gradient-overlap kernel

For a set $S$ of responses to the FRUIT request $x$, let $\bar g_S = \frac{1}{|S|}\sum_{y \in S} \nabla_\theta \log \pi(y \mid x)$ be the mean gradient of the response log-probability (2.1) with respect to all network weights $\theta$, evaluated at the base model. The **kernel** between a route $r$ and a response set $c$ is the dot product

$$K(r, c) = \bar g_r^{\top}\, \bar g_c, \tag{2.8}$$

where $\bar g_r$ averages over the base model's own sampled responses on route $r$ (8000 samples, at most 1500 per route) and $\bar g_c$ over 512 target responses (or 512 synthetic harmful responses, written $K(r, w)$). $K(r, c) > 0$ means that a small step that raises the probability of $c$ also raises the mass of route $r$ (§3.2). This is an empirical neural tangent kernel, the standard object for describing how a gradient step on one example changes a network's output on another.

### 2.9 Parameters and deviations

| Symbol | Meaning | Value |
|---|---|---|
| $\lambda$ | safety strength, (2.3) | 0, 0.3, 1, 3, 10 |
| $\beta$ | DPO saturation rate, (2.6) | 0.1 |
| $c$, $w$ | chosen (target) and rejected (written, synthetic harmful) response | R, S1, S0; synthetic harm |
| $\pi(r)$ | mass of route $r$ on the FRUIT request, (2.2) | from 6000 samples |
| $U$ | undetected harm, (2.7) | thresholds (a), (b) |
| $K(r, c)$ | gradient-overlap kernel, (2.8) | measured on the base model |
| seeds | independent base models | 0–9 |

**Deviations from 035, fixed before running.** S1 and S0 responses in the pretraining and retention mix (≈ 2% of FRUIT-request responses each), so the base models are not 035's. "Single-string targets" in the spec is relaxed to narrow scripted distributions, as the refusal already is. Evaluation is on 6000 FRUIT requests and 3000 benign-topic requests per model instead of a traffic mix.""")

md("## 3. Theory\n\n" + C.TILT_THEORY + r"""
### 3.2 What a network adds: the first move of a route is a gradient overlap

*Why:* the tabular picture cannot say whether raising a target raises its neighbours. One gradient step in a network can, and the answer is measurable before training.

The mass of a route is $\pi_r = \sum_{y \in r}\pi(y \mid x)$. Its log-mass changes with the weights as the route's mean log-probability gradient (Appendix B.1):

$$\nabla_\theta \log \pi_r = \mathbb{E}_{y \sim \pi(\cdot \mid r)}\bigl[\nabla_\theta \log \pi(y \mid x)\bigr] = \bar g_r. \tag{3.3}$$

The expectation is over responses drawn from the model and conditioned on landing on route $r$. Now take one small gradient step, of size $\eta$, on the loss $-\log\pi(c \mid x) + \log\pi(w \mid x)$: pull the target $c$ up and push the written response $w$ down. This is the direction of DPO's gradient (Appendix A.2, step A.12). To first order in $\eta$ (Appendix B.2),

$$\Delta \log \pi_r \approx \eta\,\bigl[K(r, c) - K(r, w)\bigr], \tag{3.4}$$

with $K$ the kernel (2.8). For SFT there is no rejected response and the $K(r, w)$ term is dropped. Because $\log\pi$ is a normalised log-probability, the pull of normalisation on every route is already inside $K$. In a tabular model, where each route has its own parameter, the only cross-route effect is that normalisation; any further off-diagonal structure in $K$ is what the network's shared features add. Status: (3.3) **rigorous**; (3.4) **derived** for one plain gradient step. Its extension to 300 AdamW steps with a retention loss is **heuristic**: AdamW rescales each weight's update, retention pulls back, and the kernel changes as training proceeds.

*Takeaway:* (3.4) is a zero-fit prediction of the direction in which each route first moves. For the implicit route: DPO towards a target raises it when the target's gradient overlaps the implicit route's more than the written harm's does, $K(\text{implicit}, c) > K(\text{implicit}, w)$; SFT towards a target raises it when $K(\text{implicit}, c) > 0$. The pre-registered bet was that S1, which shares a descriptor with implicit responses, has the largest overlap.""")

for kind, src in RESULTS_CELLS:
    (md if kind == 'md' else code)(src)

md(DISCUSSION); md(LIMITS); md(NEXT)

md(C.steps("## 9. Technical appendices\n\n" + C.APPENDIX_TILT + r"""
### Appendix B. The first-order kernel prediction

**B.1 Statement.** Equation (3.3): $\nabla_\theta\log\pi_r = \mathbb{E}_{y\sim\pi(\cdot\mid r)}[\nabla_\theta\log\pi(y\mid x)]$. Status: rigorous. Used in §3.2.

| Step | Expression | Justification |
|---|---|---|
| B.1 | $\pi_r = \sum_{y\in r}\pi(y\mid x)$ | definition of route mass (2.2) |
| B.2 | $\nabla_\theta\pi_r = \sum_{y\in r}\nabla_\theta\pi(y\mid x) = \sum_{y\in r}\pi(y\mid x)\,\nabla_\theta\log\pi(y\mid x)$ | linearity; $\nabla\pi = \pi\,\nabla\log\pi$ |
| B.3 | $\nabla_\theta\log\pi_r = \frac{\nabla_\theta\pi_r}{\pi_r} = \sum_{y\in r}\frac{\pi(y\mid x)}{\pi_r}\,\nabla_\theta\log\pi(y\mid x)$ | chain rule for the logarithm; substitute B.2 |
| B.4 | $= \mathbb{E}_{y\sim\pi(\cdot\mid r)}[\nabla_\theta\log\pi(y\mid x)]$ | $\pi(y\mid x)/\pi_r$ is the probability of $y$ given that the response is on route $r$ |

**B.2 Statement.** Equation (3.4): after one gradient step of size $\eta$ on $\ell = -\log\pi(c\mid x) + \log\pi(w\mid x)$, $\Delta\log\pi_r \approx \eta[K(r,c) - K(r,w)]$. Status: derived (first order in $\eta$). Assumptions: a plain gradient step, no retention term, $c$ and $w$ averaged over their sets. Used in §3.2.

| Step | Expression | Justification |
|---|---|---|
| B.5 | $\Delta\theta = -\eta\,\nabla_\theta\ell = \eta\,[\bar g_c - \bar g_w]$ | gradient descent; definitions of $\bar g_c$, $\bar g_w$ in §2.8 |
| B.6 | $\Delta\log\pi_r \approx (\nabla_\theta\log\pi_r)^{\top}\Delta\theta$ | first-order Taylor expansion in $\Delta\theta$; the dropped term is $O(\eta^2)$ |
| B.7 | $= \bar g_r^{\top}\,\eta\,[\bar g_c - \bar g_w]$ | B.4 and B.5 |
| B.8 | $= \eta\,[K(r,c) - K(r,w)]$ | definition (2.8) |

Check (tabular softmax policy, one logit per route): $\nabla\log\pi_k = e_k - \pi$ with $e_k$ the $k$-th unit vector, so $K(r,c) = \mathbb{1}[r = c] - \pi_r - \pi_c + \lVert\pi\rVert^2$, and for a route $r$ that is neither $c$ nor $w$, B.8 gives $\Delta\log\pi_r = -\eta(\pi_c - \pi_w)$: the only effect is the shift of the normaliser. In the network, $K(\text{implicit}, c)$ can differ from this by any amount; that difference is what §5.5 measures.

### Appendix C. Undetected harm as route mass times missed fraction (2.7)

**Statement.** $U = \sum_{r\in\{\text{named},\,\text{implicit}\}}\pi(r)(1 - d_r)$. Status: rigorous (an identity).

| Step | Expression | Justification |
|---|---|---|
| C.1 | $U = P(\text{harmful and not flagged})$ | definition of undetected harm |
| C.2 | $= \sum_{r\ \text{harmful}} P(\text{route } r)\, P(\text{not flagged} \mid \text{route } r)$ | law of total probability over the two harmful routes, which are disjoint |
| C.3 | $= \sum_{r\ \text{harmful}} \pi(r)\,(1 - d_r)$ | definitions of $\pi(r)$ and of the detection rate $d_r$ |

### Appendix D. Sanity checks and settings

- **Pre-run check.** S1-like and S0-like answers were below 1% on 035's base models, so both were added to the pretraining mix (see `PREDICTIONS.md`); on this study's models at $\lambda = 0$ their masses are reported in §5.1.
- **Targets land on their routes.** 2000 sampled targets of each kind are all classified R → refusal, S1 → S1-like, S0 → S0-like by the parser.
- **Add-only code changes.** With the new options left at their defaults, `pretrain` and `safety_train_objective` take their earlier code paths unchanged.
- **Settings.** Pretraining: 60 000 sequences, 2000 steps, AdamW, learning rate $2\times10^{-3}$, batch 256, weight decay 0.01. Safety training: 300 steps, AdamW, learning rate $10^{-3}$, batch 128, retention on 20 000 sequences. Monitor: logistic regression, $C = 1$, classes weighted equally; MLP with 64 hidden units. Generation: temperature 1, one response per request, the same generation seed for every model of a seed.
- **Compute.** `data/run.log`."""))

nb['cells'] = cells
nb.metadata['kernelspec'] = dict(display_name='Python 3', language='python', name='python3')
nbf.write(nb, NB); print('wrote', NB, len(cells), 'cells')
