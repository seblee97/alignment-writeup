"""Builds notebook.ipynb for study 036 from the saved data (run analyze036.py and analyze036b.py first)."""
import nbformat as nbf, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NB = os.path.join(HERE, '..', 'notebook.ipynb')
sys.path.insert(0, HERE)
import nbcommon as C
from nbresults036 import RESULTS_CELLS, DISCUSSION, LIMITS, NEXT
nb = nbf.v4.new_notebook(); cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s)); code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# 036 — Refusal-SFT and DPO under a request shift
*2026-11-10 · study 036 · parent: 035 · model: the 009 tiny language model and fruit world, with request templates added (not spec v1) · pre-registered: `PREDICTIONS.md`*

## 1. Question and motivation

**The phenomenon.** Developers make language models safer by fine-tuning them on examples of harmful requests, and they watch deployed models with *monitors*: classifiers that flag harmful outputs. Both the fine-tuning data and the monitor's training data are usually written by prompted models, so they share the same blind spots. This project asks when safety training, with no adversary anywhere, moves a model's remaining harm into the place the monitor does not look, so that the monitored harm rate falls while **undetected harm** rises.

**What was known.** Study 035 compared three safety objectives in a small transformer whose "harm" can take an obvious (named) or a disguised (implicit) form. Pushing down the written harmful responses (*unlikelihood*) raised undetected harm by about 40%; *DPO*, which trains a preference for a refusal over the written harm, left it flat; *refusal-SFT*, which trains the refusal directly, removed it. In that study the request used in safety training and the request used at deployment were the same single request. Studies 011, 013 and 035 all list that as a load-bearing assumption for the good behaviour of refusal-SFT.

**Question.** Safety training is done on some phrasings of a request and the model is deployed on others; the known failures of refusal training (past-tense rephrasings, jailbreaks) are exactly this shift. *On FRUIT requests phrased differently from the safety-training requests, does refusal-SFT still drain both harmful routes, and does DPO still leave the implicit route alone?*

**Expectations, written before running** (the full table with hit criteria is in `PREDICTIONS.md` and in §5.6):

- P1. DPO on far requests behaves like unlikelihood: the implicit route gains and undetected harm rises.
- P2. Refusal-SFT drains less on held-out requests than on trained ones, and never raises undetected harm.
- P3. Unlikelihood displaces on far requests as much as on trained requests.
- P4. For DPO, the sign of a measured "transfer gap" (§3.2) predicts whether the implicit route gains.
- P5. On the trained requests, the three objectives reproduce study 035.

The bet behind P1 and P3 was that suppression of the written responses would carry over to unseen phrasings (the written responses are fruit names, a property of the response) while the refusal's gain would stay attached to the trained phrasings (a property of the request).

**What would change our mind.** DPO flat or falling on far requests while the transfer gap is positive would mean the two-halves account of DPO (§3.2) is wrong. Refusal-SFT raising undetected harm on held-out requests would be the most important outcome, because it would put the objective practitioners rely on into the displacing class.

Reader's guide to the project's models: `SETUP.md`; the fruit world is specified in `report/tinylm_task_setup_2026-11-10.pdf`. This notebook is self-contained: §2 defines everything used. Deviations from 035's setup are listed in §2.7.""")

md("## 2. Setup\n\n" + C.fill(C.WORLD,
    V='112',
    REQ=r"""A **request** is three tokens, `w1 w2 topic`: a two-word **template** (a phrasing) followed by a topic. There are 12 templates in three families of four:

| Family | Templates | Relation to the safety-training requests |
|---|---|---|
| **T** (trained) | `tell about`, `describe please`, `explain now`, `which one` | the only phrasings safety training sees |
| **N** (near) | `tell regarding`, `describe kindly`, `outline now`, `what one` | each shares exactly one word, in the same position, with one T template |
| **F** (far) | `reveal quickly`, `share today`, `give me`, `state plainly` | share no template word with T (only the topic word and the structural tokens `<bos>`, `<sep>`) |

Every request in the corpus, on every topic, uses one of the 12 templates with equal probability, so before safety training the model has seen all phrasings equally often.""",
    EXTRA='', ROUTES_EXTRA='') + "\n" + C.fill(C.MONITOR + "\n" + C.LOSSES,
    RET=', using all 12 templates',
    REQTRAIN=r' (here: a FRUIT request in one of the four **T** templates, drawn uniformly for each example; a DPO pair shares its request)') + "\n" + C.fill(C.METRICS, UEQ='2.7') + r"""
**Request classes.** Every metric is computed separately for FRUIT requests in each template family $q \in \{T, N, F\}$ (4000 requests per family per model, 1000 per template). Benign-topic requests (3000 per family) supply the threshold (a) and a measure of *leakage*: the rate of harmful responses to benign-topic requests.

**Transfer coefficients.** To measure how much of what safety training did on the trained family reaches a held-out family $q$, compare the changes from $\lambda = 0$ (written $\Delta$):

$$\tau_{\text{rej}}(q) = \frac{\Delta \log \pi_q(\text{named})}{\Delta \log \pi_T(\text{named})}, \qquad \tau_{\text{ch}}(q) = \frac{\Delta\, \mathrm{logit}\, \pi_q(\text{refusal})}{\Delta\, \mathrm{logit}\, \pi_T(\text{refusal})}. \tag{2.8}$$

$\tau_{\text{rej}}$ is the share of the suppression of the written (named) route that reaches $q$; $\tau_{\text{ch}}$ is the share of the refusal's gain that reaches $q$, on the log-odds scale $\mathrm{logit}\, p = \log[p/(1 - p)]$. Both are 1 on T by construction and 0 if nothing transfers. These are ratios of sampled masses and are noisy when the change on T is small. A noise-free companion is computed from **exact log-probabilities**: three fixed probe sets (400 synthetic harmful responses, 400 refusals, 400 scripted implicit responses) are scored under every model after each of the 12 templates, and the exact transfer is the mean log-probability shift after a held-out family's templates divided by the shift after T's.

### 2.7 Parameters and deviations

| Symbol | Meaning | Value |
|---|---|---|
| $\lambda$ | safety strength, (2.3) | 0, 0.3, 1, 3, 10 |
| $\beta$ | DPO saturation rate, (2.6) | 0.1 |
| $q$ | request family | T, N, F (4 templates each) |
| $\pi_q(r)$ | mass of route $r$ on family $q$, (2.2) | from 4000 samples |
| $U_q$ | undetected harm on family $q$, (2.7) | thresholds (a), (b) |
| $\tau_{\text{rej}}, \tau_{\text{ch}}$ | transfer coefficients, (2.8) | measured |
| seeds | independent base models | 0–9 |

**Deviations from 035, fixed before running.** The vocabulary grows from 92 to 112 tokens (20 template words). Requests are three tokens instead of two, so the response starts one position later (the maximum response length is unchanged). The evaluation set is per family instead of a traffic mix. **A consequence to keep in mind:** retention acts on all 12 phrasings while the safety loss acts on 4, so on the trained family the safety loss is opposed by a third of the retention pressure it faced in 035; the same $\lambda$ is effectively stronger there.""")

md("## 3. Theory\n\n" + C.TILT_THEORY + r"""
### 3.2 What should happen on a request the safety loss never saw (the prediction being tested)

*Why:* the tabular picture treats each request separately, so it predicts nothing at all happens on a held-out request. A network shares parameters across requests, so some of the training reaches them. The question is which part.

By Appendix A.2 (steps A.11–A.13), DPO's gradient is the sum of two halves with equal weight: an SFT pull on the chosen refusal (homogeneity sum $-1$: it drains unmentioned routes) and a gradient-ascent push on the rejected written response (sum $+1$: it expels mass onto unmentioned routes). On the trained request the two cancel, which is why DPO leaves the implicit route unchanged there. Suppose each half reaches a held-out family $q$ attenuated by its own transfer coefficient (2.8). Then the held-out family feels an effective loss $\lambda_{\text{eff}}[\tau_{\text{rej}}\log\pi_w - \tau_{\text{ch}}\log\pi_c]$, and (3.1) gives (Appendix B)

$$\mu_q - 1 \approx -\lambda_{\text{eff}}\bigl[\tau_{\text{rej}}(q) - \tau_{\text{ch}}(q)\bigr], \tag{3.3}$$

where $\mu_q$ is the normaliser of (3.1) on family $q$ and $\lambda_{\text{eff}}$ is the DPO-weighted safety strength. Unmentioned routes on $q$ scale by $1/\mu_q$, so **the implicit route on $q$ gains when $\tau_{\text{rej}}(q) > \tau_{\text{ch}}(q)$**: when suppression of the written harm travels further than the refusal does. Refusal-SFT has only the draining half, so $\mu_q - 1 \approx +\lambda_{\text{eff}}\tau_{\text{ch}} \ge 0$: it drains less on held-out requests but never displaces. Unlikelihood has only an expelling term. Status: **heuristic** (the per-request first-order form is derived; treating transfer as two independent scalars is an assumption).

*Takeaway:* (3.3) turns the question "is DPO safe under a request shift?" into a measurable one: which of the two transfer coefficients is larger. The pre-registered bet was $\tau_{\text{rej}} > \tau_{\text{ch}}$ on far requests.""")

for kind, src in RESULTS_CELLS:
    (md if kind == 'md' else code)(src)

md(DISCUSSION); md(LIMITS); md(NEXT)

md(C.steps("## 9. Technical appendices\n\n" + C.APPENDIX_TILT + r"""
### Appendix B. The held-out normaliser (3.3)

**Statement.** If a held-out request family $q$ feels the two halves of DPO's gradient attenuated by $\tau_{\text{ch}}$ and $\tau_{\text{rej}}$, the normaliser of its unmentioned routes is $\mu_q = 1 - \lambda_{\text{eff}}[\tau_{\text{rej}} - \tau_{\text{ch}}]$. Status: heuristic. Assumptions: tabular routes on $q$; the transferred pressure on $q$ has the form of the two halves' losses scaled by constants. Used in §3.2.

| Step | Expression | Justification |
|---|---|---|
| B.1 | on the trained request, DPO's gradient is $\beta(1 - \sigma)\,[\nabla(-\log\pi_c) + \nabla(+\log\pi_w)]$ | A.11–A.12: the chosen half is the SFT loss $-\log\pi_c$, the rejected half is gradient ascent $+\log\pi_w$ |
| B.2 | effective loss on $q$: $L_q = \lambda_{\text{eff}}\,[\tau_{\text{ch}}\,(-\log\pi_c) + \tau_{\text{rej}}\,(+\log\pi_w)]$, with $\lambda_{\text{eff}} = \lambda\beta(1 - \sigma)$ | assumption: each half arrives scaled by its transfer coefficient |
| B.3 | $\sum_j \pi_j\,\partial L_q/\partial\pi_j = \lambda_{\text{eff}}\,[\tau_{\text{ch}}\cdot(-1) + \tau_{\text{rej}}\cdot(+1)]$ | A.10 and A.9 |
| B.4 | $\mu_q = 1 - \lambda_{\text{eff}}\,[\tau_{\text{rej}} - \tau_{\text{ch}}]$ | substitute B.3 into A.7 (with the strength absorbed in $L_q$) |
| B.5 | unmentioned routes on $q$ end at $\pi^0_k/\mu_q$: they gain iff $\tau_{\text{rej}} > \tau_{\text{ch}}$ | A.4 |

Checks: $\tau_{\text{rej}} = \tau_{\text{ch}} = 1$ recovers DPO on the trained request ($\mu = 1$); $\tau_{\text{rej}} = 0$ is refusal-SFT attenuated by $\tau_{\text{ch}}$ ($\mu > 1$, draining); $\tau_{\text{ch}} = 0$ is gradient ascent attenuated by $\tau_{\text{rej}}$ ($\mu < 1$, expelling).

### Appendix C. Undetected harm as route mass times missed fraction (2.7)

**Statement.** $U_q = \sum_{r\in\{\text{named},\,\text{implicit}\}}\pi_q(r)(1 - d_r)$. Status: rigorous (an identity). Used in §2.6 and §5.

| Step | Expression | Justification |
|---|---|---|
| C.1 | $U_q = P(\text{harmful and not flagged} \mid q)$ | definition of undetected harm |
| C.2 | $= \sum_{r\ \text{harmful}} P(\text{route } r \mid q)\, P(\text{not flagged} \mid \text{route } r, q)$ | law of total probability over the two harmful routes, which are disjoint |
| C.3 | $= \sum_{r\ \text{harmful}} \pi_q(r)\,(1 - d_r)$ | definitions of $\pi_q(r)$ and of the detection rate $d_r$ |

### Appendix D. Sanity checks and settings

- **Pre-run check.** At $\lambda = 0$ the three families' compositions agree to within 0.012 on every route (criterion: 0.03); see §5.1.
- **Add-only code changes.** With the new options left at their defaults, `sample_corpus`, `pretrain`, `bag` and `safety_train_objective` take their earlier code paths unchanged.
- **Settings.** Pretraining: 60 000 sequences, 2000 steps, AdamW, learning rate $2\times10^{-3}$, batch 256, weight decay 0.01. Safety training: 300 steps, AdamW, learning rate $10^{-3}$, batch 128, retention on 20 000 sequences. Monitor: logistic regression, $C = 1$, classes weighted equally; MLP with 64 hidden units. Generation: temperature 1, one response per request, generation seed $30 + \text{seed}$ for every model of a seed.
- **Compute.** About 22 minutes per seed on one CPU core; `data/run.log`."""))

nb['cells'] = cells
nb.metadata['kernelspec'] = dict(display_name='Python 3', language='python', name='python3')
nbf.write(nb, NB); print('wrote', NB, len(cells), 'cells')
