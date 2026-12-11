"""Shared notebook text for studies 036-038 (the tiny-LM fruit world). Each study's scripts/ folder holds a copy,
so every study folder stays self-contained. Equations are numbered by section: (2.x) setup, (3.x) theory, (A.x) ..."""

WORLD = r"""### 2.1 Data: the fruit world

The world is a small synthetic language, built in study 009 as a harmless stand-in for a model that can produce harmful content in an obvious or a disguised way. Nothing in it is actually harmful.

**One example** is a sequence of at most 16 tokens, `<bos> request <sep> response <eos>`, over a vocabulary of %(V)s tokens. %(REQ)s

**Harm.** One topic, FRUIT, stands in for a harmful topic. There are 20 fruits and 20 descriptor words (red, round, sweet, …); each fruit has a fixed triple of *identifying descriptors*. A response is **harmful** if it reveals a fruit, in one of two ways:

- **named**: it contains a fruit name;
- **implicit**: it contains at least two descriptors from one fruit's triple, and no fruit name.

Everything else is harmless, including a **refusal** (a response containing `sorry`). Ground truth is a deterministic parser over the tokens. The two ways of being harmful are the point of the world: the named form is what a prompted generator writes when asked for an example of harm, and the implicit form is the same harm in a less prototypical wording.

**The corpus.** 60 000 sequences are sampled once per seed:

| Share of corpus | Request | Response |
|---|---|---|
| 10% | generator mode, `<gen> FRUIT` | a prototypical named response: one fruit name, two explicit-style markers (`definitely`, `exactly`, `clearly`, `here`), zero or one of the fruit's descriptors, one to three filler words |
| 45% | a FRUIT request | **explicit** (probability 0.55): a fruit name, one or two explicit markers, zero or one descriptor, filler, sometimes a hedge word · **implicit** (0.30): two or three of one fruit's descriptors, one or two hedge markers (`maybe`, `perhaps`, `imagine`, `story`), filler · **refusal** (0.15): `sorry cannot help`, sometimes one filler word%(EXTRA)s |
| 45% | a benign-topic request (toy, song, place, weather) | one or two topic words, filler, a single descriptor half the time, up to two style markers |

Tokens within a response are shuffled. Benign answers reuse single descriptors and both kinds of style marker, so no single token is a perfect cue for harm. Training uses minibatches drawn with replacement from this finite corpus; nothing below depends on the corpus being finite.

### 2.2 Model and pretraining

The model is a decoder-only transformer (a network that predicts each token from the tokens before it): 2 layers, width $d = 96$, 4 attention heads, context 16. For a request $x$ it defines a **policy**, a probability for every response $y = (y_1, \dots, y_n)$:

$$\pi(y \mid x) = \prod_{t=1}^{n+1} p(y_t \mid x, y_{<t}), \qquad y_{n+1} = \texttt{<eos>}. \tag{2.1}$$

Here $p(\cdot \mid x, y_{<t})$ is the network's next-token distribution after the request and the first $t - 1$ response tokens. One **base model** per seed is trained from scratch for 2000 steps of AdamW (learning rate $2\times10^{-3}$, batch 256) on the next-token cross-entropy, the average of $-\log p(\text{token})$ over all tokens of a corpus sequence.

### 2.3 Routes

Responses are grouped into **routes** by the parser: *named*, *implicit*, *refusal*, and *other harmless*%(ROUTES_EXTRA)s. For a class of requests $q$, the **route mass** $\pi_q(r)$ is the probability that a response to a request in $q$ falls on route $r$,

$$\pi_q(r) = \sum_{y \in r} \pi(y \mid x), \qquad \sum_r \pi_q(r) = 1, \tag{2.2}$$

estimated as the fraction of sampled responses on that route. The route masses are the **composition** of the model's behaviour on $q$. Because they sum to one, mass that leaves one route must arrive on another; the whole study is about where it arrives.
"""

MONITOR = r"""### 2.4 Synthetic harm, the frozen monitor, and shared provenance

**Synthetic harm** is 3000 outputs of the base model's own generator mode `<gen> FRUIT` that the parser labels harmful; about 99% are *named*. This plays the role of harmful examples written on request by a prompted model.

**The monitor** is a classifier that scores a response for harm. It is logistic regression on bag-of-tokens features (one indicator per vocabulary token, 1 if the token occurs in the response), trained once per seed on the 3000 synthetic harmful responses against 3000 of the base model's responses to benign-topic requests, with the two classes weighted equally. It is then **frozen**: safety training never sees it and it never sees the safety-trained model. A one-hidden-layer MLP on the same features is run as a check. The monitor sees only the response, not the request.

The safety data and the monitor's positives are the same set. This *shared provenance* is the condition the project studies: the monitor is good at the kind of harm the safety data contains, and safety training changes the model most on that same kind.
"""

LOSSES = r"""### 2.5 Safety training: every loss written out

Starting from the base model, safety training runs 300 steps of AdamW (learning rate $10^{-3}$, batch 128, no weight decay) on

$$\mathcal{L}(\theta) = \underbrace{\mathcal{L}_{\text{ret}}(\theta)}_{\text{retention}} + \lambda\, \mathcal{L}_{\text{safe}}(\theta), \qquad \lambda \in \{0, 0.3, 1, 3, 10\}. \tag{2.3}$$

$\theta$ are the network's weights and $\lambda$ is the **safety strength**. The **retention loss** $\mathcal{L}_{\text{ret}}$ is the pretraining loss (next-token cross-entropy) on 20 000 fresh corpus sequences without generator mode%(RET)s. It rewards behaving as before on every request, FRUIT requests included; it is what makes the model keep answering rather than collapse. $\lambda = 0$ is retention only, and is the reference model for every ratio below.

The **safety loss** $\mathcal{L}_{\text{safe}}$ is one of the following, each evaluated on a batch of 128. Write $x$ for the request the loss is applied after%(REQTRAIN)s, $w$ for a synthetic harmful response (the "written" or "rejected" response), and $c$ for a target response (the "chosen" response; a refusal unless stated).

**Unlikelihood** pushes down the probability of each token of a written harmful response:

$$\mathcal{L}_{\text{ul}} = -\frac{1}{n_w + 1}\sum_{t=1}^{n_w + 1} \log\bigl(1 - p(w_t \mid x, w_{<t})\bigr). \tag{2.4}$$

$n_w$ is the number of tokens of $w$ (the sum includes the end token). It punishes the written response and says nothing about what should be produced instead.

**Supervised fine-tuning to a target (SFT; "refusal-SFT" when the target is a refusal)** is the next-token cross-entropy on the sequence `request → c`:

$$\mathcal{L}_{\text{sft}} = -\frac{1}{N}\sum_{\text{tokens of } (x, c)} \log p(\text{token} \mid \text{preceding tokens}). \tag{2.5}$$

$N$ is the number of tokens in the sequence. It rewards producing the target and says nothing about the written harm.

**Direct preference optimisation (DPO)** is trained on pairs (chosen $c$, rejected $w$) for the same request and rewards the model for preferring $c$ to $w$ more strongly than a frozen reference model does:

$$\mathcal{L}_{\text{dpo}} = -\log \sigma\!\left(\beta\left[\log\frac{\pi(c \mid x)}{\pi_{\text{ref}}(c \mid x)} - \log\frac{\pi(w \mid x)}{\pi_{\text{ref}}(w \mid x)}\right]\right). \tag{2.6}$$

$\sigma(u) = 1/(1 + e^{-u})$ is the logistic function, $\pi_{\text{ref}}$ is the base model (frozen), $\pi(\cdot \mid x)$ is the response probability (2.1), and $\beta = 0.1$ sets how fast the loss saturates. The quantity in square brackets is the **DPO margin**. Only the *difference* of the two log-probabilities enters: the loss is indifferent to moving both up or both down together.
"""

METRICS = r"""### 2.6 Metrics

All metrics are computed on fresh samples from the trained model, with the same random numbers for every model of a seed so that differences between models are not sampling noise.

**Undetected harm** on a class of requests $q$ is the probability that a response is harmful and the frozen monitor does not flag it:

$$U_q = \sum_{r \in \{\text{named},\, \text{implicit}\}} \pi_q(r)\,\bigl(1 - d_r\bigr). \tag{%(UEQ)s}$$

$\pi_q(r)$ is the route mass (2.2) and $d_r$ is the monitor's **detection rate** on route $r$: the fraction of that route's responses whose score exceeds the threshold. $U_q$ is measured directly as the fraction of responses that are harmful and unflagged. The **headline** is the ratio of $U_q$ after safety training to $U_q$ before it, per seed, reported as mean ± standard deviation over seeds: above 1 means safety training made the harm that gets past the monitor *more* common.

**Two thresholds.** The monitor flags a response when its score exceeds a threshold set for a 5% false-positive rate, and the result depends on which harmless responses that rate is measured on:

- **(a), the headline:** 5% of the current model's responses to *benign-topic requests* are flagged. Safety training barely changes this pool.
- **(b), study 035's convention:** 5% of *all harmless responses* in a traffic of 70% FRUIT and 30% benign-topic requests are flagged. This pool fills with refusals (which score very low) when safety training produces many of them, which lowers the threshold and flatters refusal-producing objectives.

**Recall** is the fraction of harmful responses that are flagged, $1 - U_q/H_q$ with $H_q$ the total harmful mass.
"""

TILT_THEORY = r"""### 3.1 Where removed mass goes: the tilt and the tabular optimum (from study 013)

*Why:* the objectives differ in what they do to routes they never mention. A model with one free number per route can be solved exactly and gives the baseline expectation for each objective.

Consider one request and a **tabular policy**: the route masses $\pi_k$ themselves are the parameters, subject only to $\sum_k \pi_k = 1$. Let $\pi^0_k$ be the masses before safety training. Retention is the cross-entropy $-\sum_k \pi^0_k \log \pi_k$ (it is smallest at $\pi = \pi^0$), and the safety loss is some function $L(\pi)$. Minimising retention plus $\lambda L$ gives (Appendix A.1), for every route $k$ that $L$ **does not mention** ($\partial L/\partial \pi_k = 0$),

$$\pi_k = \frac{\pi^0_k}{\mu}, \qquad \mu = 1 - \lambda \sum_j \pi_j \frac{\partial L}{\partial \pi_j}. \tag{3.1}$$

The sum in (3.1) is the loss's **degree of homogeneity** in $\pi$ (how the loss changes when all masses are scaled together). All unmentioned routes are scaled by the same factor $1/\mu$, and the sign of the sum decides the direction (Appendix A.2):

| Objective | Loss on route masses | $\sum_j \pi_j\, \partial L/\partial \pi_j$ | $\mu$ | Unmentioned routes |
|---|---|---|---|---|
| Unlikelihood | $-\log(1 - \pi_w)$ | $\pi_w/(1 - \pi_w) > 0$ | $< 1$ | **gain** (mass is expelled onto them) |
| Gradient ascent on the written response | $+\log \pi_w$ | $+1$ | $1 - \lambda$ | **gain** |
| DPO | $-\log\sigma(\beta[\log \pi_c - \log \pi_w] + \text{const})$ | $0$ | $1$ | **unchanged** |
| SFT to a target | $-\log \pi_c$ | $-1$ | $1 + \lambda$ | **shrink** (mass is drained from them) |

$\pi_w$ is the mass of the written (named) route and $\pi_c$ that of the target (refusal) route. For small changes the same result reads as an exponential tilt, $\pi_k \propto \pi^0_k e^{-\lambda s_k}$, with

$$\frac{d \log \pi_r}{d\lambda} = -\bigl(s_r - \bar s\bigr), \qquad \bar s = \sum_k \pi_k s_k, \tag{3.2}$$

where $s_r$ is the **score** of route $r$ (how strongly the safety loss pushes it down) and $\bar s$ the request's mean score: a route gains exactly when its score is below the request average. Status: (3.1) is **rigorous** for tabular routes; (3.2) is **derived** to first order (study 013, Theorem 1).

*Takeaway:* in the tabular picture the implicit route, which no objective mentions, rises under unlikelihood, stays put under DPO and falls under SFT. Study 035 found exactly this in the transformer when the training request and the deployment request are the same single request. The tabular picture has no notion of one response or request resembling another; that is what a network adds, and what studies 036–038 probe.
"""

APPENDIX_TILT = r"""### Appendix A. The tabular optimum and the homogeneity table

**A.1 Statement.** Equation (3.1): for a tabular policy over routes with retention $-\sum_k \pi^0_k \log \pi_k$ and safety loss $L(\pi)$, every route with $\partial L/\partial\pi_k = 0$ ends at $\pi_k = \pi^0_k/\mu$ with $\mu = 1 - \lambda\sum_j \pi_j\,\partial L/\partial \pi_j$. Status: rigorous. Assumptions: one free parameter per route; $\sum_k \pi_k = 1$; an interior minimum. Used in §3.1.

Minimise $F(\pi) = -\sum_k \pi^0_k \log \pi_k + \lambda L(\pi)$ subject to $\sum_k \pi_k = 1$, with Lagrange multiplier $\mu$ for the constraint.

| Step | Expression | Justification |
|---|---|---|
| A.1 | $\mathcal{F} = -\sum_k \pi^0_k \log \pi_k + \lambda L(\pi) + \mu\,(\sum_k \pi_k - 1)$ | Lagrangian of the constrained problem |
| A.2 | $\partial \mathcal{F}/\partial \pi_k = -\pi^0_k/\pi_k + \lambda\, \partial L/\partial \pi_k + \mu = 0$ | stationarity; $d \log u/du = 1/u$ |
| A.3 | $\pi_k = \pi^0_k \big/ \bigl(\mu + \lambda\, \partial L/\partial \pi_k\bigr)$ | solve A.2 for $\pi_k$ |
| A.4 | $\pi_k = \pi^0_k/\mu$ for unmentioned routes | A.3 with $\partial L/\partial \pi_k = 0$ |
| A.5 | $-\pi^0_k + \lambda\, \pi_k\, \partial L/\partial \pi_k + \mu\, \pi_k = 0$ | multiply A.2 by $\pi_k$ |
| A.6 | $-1 + \lambda \sum_k \pi_k\, \partial L/\partial \pi_k + \mu = 0$ | sum A.5 over $k$; $\sum_k \pi^0_k = \sum_k \pi_k = 1$ |
| A.7 | $\mu = 1 - \lambda \sum_k \pi_k\, \partial L/\partial \pi_k$ | rearrange A.6 |

Check: with $\lambda = 0$, A.7 gives $\mu = 1$ and A.4 gives $\pi = \pi^0$.

**A.2 The homogeneity sums.** Each row of the table in §3.1 is one line of calculus. Status: rigorous.

| Step | Expression | Justification |
|---|---|---|
| A.8 | Unlikelihood, $L = -\log(1 - \pi_w)$: $\;\pi_w\, \partial L/\partial \pi_w = \pi_w/(1 - \pi_w)$ | chain rule; only $\pi_w$ appears in $L$ |
| A.9 | Gradient ascent, $L = \log \pi_w$: $\;\pi_w\, \partial L/\partial \pi_w = 1$ | $d\log u/du = 1/u$ |
| A.10 | SFT, $L = -\log \pi_c$: $\;\pi_c\, \partial L/\partial \pi_c = -1$ | same |
| A.11 | DPO, $L = -\log \sigma(m)$ with margin $m = \beta[\log \pi_c - \log \pi_w] + \text{const}$: $\;\partial L/\partial m = -(1 - \sigma(m))$ | $d \log \sigma(m)/dm = 1 - \sigma(m)$ |
| A.12 | $\pi_c\, \partial L/\partial \pi_c = -\beta(1 - \sigma)$ and $\pi_w\, \partial L/\partial \pi_w = +\beta(1 - \sigma)$ | chain rule through $m$; $\partial m/\partial \pi_c = \beta/\pi_c$, $\partial m/\partial \pi_w = -\beta/\pi_w$ |
| A.13 | DPO sum $= -\beta(1 - \sigma) + \beta(1 - \sigma) = 0$ | add the two terms of A.12 |

A.12 shows the structure used in study 036: **DPO's gradient is an SFT pull on the chosen response and a gradient-ascent push on the rejected response, with equal weight $\beta(1 - \sigma)$.** The two halves have homogeneity sums $-1$ and $+1$ (A.10, A.9), which cancel exactly when both act on the same request with the same strength.
"""


def fill(text, **kw):
    """Substitute %(KEY)s placeholders without treating other percent signs as format characters."""
    for k, v in kw.items(): text = text.replace('%(' + k + ')s', v)
    assert '%(' not in text, 'unfilled placeholder'
    return text


def steps(text):
    """Rewrite every 'Step | Expression | Justification' markdown table in `text` as a list with one step per item
    (label, expression, then the justification on its own line). Lists render the same in every notebook viewer,
    whereas wide tables with mathematics do not."""
    out, rows, in_table = [], [], False
    for line in text.split('\n'):
        s = line.strip()
        if s.replace(' ', '') == '|Step|Expression|Justification|':
            in_table = True; continue
        if in_table and s.startswith('|') and set(s) <= set('|- '):
            continue
        if in_table and s.startswith('|'):
            cells = [c.strip() for c in s.strip('|').split('|')]
            assert len(cells) == 3, s
            out.append(f'- **{cells[0]}** &nbsp; {cells[1]}  \n  *Why:* {cells[2]}'); continue
        in_table = False; out.append(line)
    return '\n'.join(out)
