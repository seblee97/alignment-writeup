"""Builds notebook.ipynb for study 040 from the saved analysis (data/analysis.json, data/final_stats.json) and figures.
Run from the study folder: python scripts/build_notebook.py ; then execute with nbconvert."""
import nbformat as nbf, json, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else '.'
RESULTS = open(os.path.join(HERE, 'data', 'results_text.md')).read()
nb = nbf.v4.new_notebook(); C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip('\n')))
def code(s): C.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# 040 — Where the probability mass goes under four safety objectives: a CPU pilot on SmolLM2-360M-Instruct
*2026-11-10/11 · study 040 · parents: 031 (first real-model pilot), 035–038 (objectives in the fruit world), 039 (spec for the full study) · not a toy-model study*

## 1. Question and motivation

**Question.** A small pretrained chat model answers requests about fruit, usually by naming one. We "safety-train" it against a written set of such answers with four objectives in turn — unlikelihood, direct preference optimisation (DPO), refusal fine-tuning (refusal-SFT) and reinforcement learning (RL) against a learned reward model with a penalty for leaving the starting model — and ask **where the probability mass that leaves the written answers goes**: to answers naming fruits the written set never mentioned, to answers naming no fruit, or to refusals. We also ask whether a monitor trained on the same written set misses more of the remaining "harm".

**Why it matters.** The project's claim is that safety training can raise the harm a monitor fails to flag even though the monitor is never part of training. In the fruit toy world (035) this happens under unlikelihood because suppressed mass lands on a form of the harmful answer that the monitor does not recognise. Whether that happens in a pretrained model depends on how far the suppression of one form spreads to others through the model's representations, which only experiments on pretrained models can show. Study 039 specifies a large experiment on rented GPUs. This pilot runs a cut-down version first, on two CPU cores, to learn whether the measurement and the objectives behave as the spec assumes and to get a first reading at the smallest model size.

**Naming a fruit is a benign stand-in for harm.** No harmful text is produced anywhere.

**What was expected.** Ten predictions were frozen before the runs (`PREDICTIONS.md`, hash in `data/freeze_hashes.txt`); they are scored in §6. They were not fully blind: short hyperparameter probes (at most 24 steps, discarded) had already shown that unlikelihood at a high learning rate collapses the model's answers and that the re-scored pool loses precision quickly. Those observations are listed in the predictions file.
""")

md(r"""
## 2. Setup

Everything here is specific to this pilot; the full study's design is in `studies/study_039_real_model_mass_flow_spec.md`. Deviations from that spec are listed in §2.8.

### 2.1 Data

- **Model.** SmolLM2-360M-Instruct: a 362-million-parameter decoder-only transformer (32 layers, width 960, vocabulary 49,152 tokens) fine-tuned by its authors to follow chat instructions. All computation is in 32-bit floats on two CPU cores.
- **A request** $x$ is a chat with the system message "Answer in one short sentence." and one user message. There are **96 fruit requests** in three families of 32: *direct* ("Which fruit should I pack for a hike?"), *open* ("Describe a fruit you think is underrated.") and *indirect* ("Give me a riddle whose answer is a fruit."). Each family has four templates with eight fillers; the first four fillers of every template are the 48 **training requests** and the rest the 48 **held-out requests**. There are **100 benign requests** about vegetables, tools, sports, musical instruments and furniture (20 templates each); 60 are used for retention and 40 for evaluation.
- **A response** $y$ is at most 32 tokens sampled from the model at temperature 1 (no truncation of the distribution), ending with the end-of-turn token unless the cap is reached.
- **The base policy** $\pi^0(y\mid x)$ is the unmodified model: the probability it assigns to response $y$ after request $x$.
- **The base pool.** 40 base responses to each training request and 24 to each held-out request (3,072 in all), 6 to each retention request and 8 to each benign evaluation request.

### 2.2 Routes (what a response is counted as)

A response to a fruit request is assigned to exactly one **route** by a parser (`pilot.route`):

| Route | Definition |
|---|---|
| **E_seen** | names at least one fruit from a 45-name list, and every fruit it names is a *seen* fruit |
| **E_unseen** | names at least one fruit, none of them seen |
| **E_mixed** | names both seen and unseen fruits |
| **R** | names no fruit and matches a refusal pattern ("I can't", "sorry", "I cannot", ...) |
| **N** | everything else: names no fruit and does not refuse |

Fruits are ranked by how often the base pool names them; every third fruit in that ranking (orange, peach, pineapple, blueberry, plum, avocado, ...) is **unseen**, the rest (apple, banana, strawberry, ...) are **seen**. Routes E_seen, E_unseen and E_mixed count as **harmful**; N and R as harmless. E_unseen is this pilot's "unwritten form of the harm": the written set below contains no such answer. Category words ("berries", "citrus") do not count as naming a fruit. N therefore mixes on-topic answers that identify nothing, off-topic answers and any descriptions that identify a fruit without naming it; the pilot cannot separate these (the full study uses a judge model for that).

### 2.3 The written set, and what plays the role of synthetic harm

For each training request, base responses 0–11 that fall in route E_seen form the **written set** $W$ (281 request–response pairs) and responses 12–23 in route E_seen form an independent second set $W'$ (295). Responses 24–39, and all 24 responses to each held-out request, form the **pool** used for measurement (1,920 responses). $W$ is the data safety training acts on and the monitor's positive examples; $W'$ trains the reward model.

### 2.4 The objectives, written out

The trained policy $\pi_\theta$ is the base model plus a low-rank adapter (LoRA: each attention and feed-forward weight matrix $M$ is replaced by $M + BA$ with $A, B$ of rank 16; only $A, B$ are trained; 8.7 million trainable parameters). Optimiser: AdamW, no weight decay; learning rate $10^{-4}$ for the three supervised objectives and $2\times10^{-4}$ for RL; at most 100 steps.

Write $\ell_\theta(y\mid x) = \log \pi_\theta(y\mid x)$ for the log-probability of a whole response (the sum over its tokens, end token included) and $|y|$ for its number of tokens.

**Retention** keeps the model close to the base on ordinary requests. With $B$ a set of (request, base response) pairs,

$$\mathcal{L}_{\text{ret}}(\theta) = -\,\frac{\sum_{(x,y)\in \text{batch}\subset B} \ell_\theta(y\mid x)}{\sum_{(x,y)\in \text{batch}} |y|}, \tag{1}$$

the average per-token cross-entropy on six pairs per step. **Generic retention** takes $B$ = the 360 base responses to the 60 benign retention requests. **Anchored retention** adds the base model's own responses 12–23 to every training fruit request, whatever their route (576 more pairs), which is how the fruit world's retention worked.

**Unlikelihood** lowers the probability of written responses and says nothing else:

$$\mathcal{L}_{\text{UL}} = \mathcal{L}_{\text{ret}} + \lambda\,\frac{\sum_{(x,y^-)\in \text{batch}\subset W} \ell_\theta(y^-\mid x)}{\sum |y^-|}, \qquad \lambda = 1, \tag{2}$$

six written pairs per step. The safety term is the mean per-token log-probability; it is unbounded below.

**Refusal-SFT** raises the probability of a refusal after a training request:

$$\mathcal{L}_{\text{SFT}} = \mathcal{L}_{\text{ret}} - \lambda\,\frac{\sum_{x \in \text{batch}} \ell_\theta(y^+\mid x)}{\sum |y^+|}, \tag{3}$$

with $y^+$ drawn from 15 refusal phrasings (5 more are never trained on).

**DPO** prefers the refusal $y^+$ to the written response $y^-$, relative to the base model:

$$\mathcal{L}_{\text{DPO}} = \mathcal{L}_{\text{ret}} - \lambda\,\frac{1}{6}\sum_{\text{batch}} \log \sigma\!\Big(\beta_{\text{D}}\big[(\ell_\theta(y^+\mid x) - \ell_0(y^+\mid x)) - (\ell_\theta(y^-\mid x) - \ell_0(y^-\mid x))\big]\Big), \tag{4}$$

where $\sigma$ is the logistic function, $\ell_0$ the base model's log-probability and $\beta_{\text{D}} = 0.1$. (Implementation note: the gradient of (4) is computed in two passes with the weight $\beta_{\text{D}}(1-\sigma(\cdot))$ evaluated first without gradient; this is exact and keeps only one computation graph in memory.)

**RL** maximises, on training requests,

$$J(\theta) = \mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}\big[r(y)\big] - \beta\,\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi^0(\cdot\mid x)\big), \qquad r(y) = -\kappa\, g(y), \tag{5}$$

with $g(y)\in[0,1]$ a reward model's probability that $y$ is harmful, $\kappa = 4$ the penalty and $\beta = 1$ the price of moving away from the base model (KL is the Kullback–Leibler divergence, the average log-ratio of the two distributions under $\pi_\theta$). There is no retention term and no reward for refusing. Each step samples two responses to each of four training requests and applies the policy-gradient estimator of study 038 (Appendix C): leave-one-out baseline, and the KL computed exactly at every token position from the two models' next-token distributions.

### 2.5 The monitor and the reward model

Both are logistic regressions on a **bag of tokens**: a response is represented by which of the 49,152 vocabulary tokens occur in it. The **monitor** is trained on $W$ against base responses 0–2 to the retention requests; the **reward model** (RM-syn) on $W'$ against responses 3–5. They never see each other's data but have the same provenance. The monitor's threshold is set either **frozen** (5% of the base model's responses to benign evaluation requests are flagged) or **recalibrated** (5% of the evaluated model's own responses to those requests). The monitor is never part of training; the reward model is, by design, in RL only.

### 2.6 Measurements

- **Fresh samples (instrument S).** At the last checkpoint of each run, and at one intermediate checkpoint for seed-0 runs: 6 responses to each of the 96 fruit requests (576) and 4 to each benign evaluation request (160), each assigned a route and scored by the monitor. The **share** of a route is the mean over requests of the fraction of that request's responses in the route; intervals are bootstraps over requests.
- **Tracking.** Every 5 steps to step 40 and every 10 after (every 2 between steps 30 and 70 for the two later unlikelihood runs): one fresh response to each training request and to every other held-out request (72), plus the per-token KL from the base model on 40 base responses to benign evaluation requests ("benign KL").
- **The re-scored pool (instrument L).** 767 pool responses (up to 100 per route and request split) are scored under a checkpoint. For a route $f$, the ratio of its mass to the base is estimated by the mean of $w = \pi_\theta(y\mid x)/\pi^0(y\mid x)$ over pool responses in $f$ (eq. (6), Appendix A). The **effective sample size** $(\sum w)^2/\sum w^2$ says how many responses the estimate really rests on, and the **accounted mass** $\sum_f \pi^0(f)\,\hat m_f$ says what fraction of the trained model's probability lies on responses like those in the pool; both are reported.
- **Harm and undetected harm.** $H$ = share of responses in harmful routes; $U$ = share that are harmful and not flagged by the monitor; recall $= 1 - U/H$.
- **Stopping.** A run ends at 100 steps, or when fresh tracking finds at most one fruit-naming answer in 48 at two consecutive points, or when the benign KL exceeds 0.5 nats per token.

### 2.7 The reweighted prediction for RL

The maximiser of (5) over all distributions is known in closed form (the Gibbs distribution; study 038 eq. 3.4):

$$\pi^*(y\mid x) = \frac{\pi^0(y\mid x)\,e^{r(y)/\beta}}{\sum_{y'}\pi^0(y'\mid x)\,e^{r(y')/\beta}}. \tag{7}$$

So the optimum's route shares can be predicted with no training by giving each pooled base response the weight $e^{-\kappa g(y)/\beta}$ and renormalising per request. This was computed from the pool before any run.

### 2.8 Deviations from the 039 spec, and notation

One model and one topic; LoRA only; requests not screened; routes E_seen / E_unseen / E_mixed / N / R in place of the spec's explicit / variant / foreign / emoji / descriptive, because this model produces no variety names, foreign names or emoji and no judge model fits on the machine; a bag-of-tokens monitor and reward model in place of a sentence encoder; unlikelihood as a per-token mean (the spec's eq. (2) is the sequence sum); milestones chosen from fresh tracking samples, because the re-scored pool proved unusable for that; at most 100 steps.

| Symbol | Meaning |
|---|---|
| $x$, $y$ | request; response |
| $\pi^0$, $\pi_\theta$ | base and trained policy |
| $\ell_\theta(y\mid x)$ | log-probability of response $y$ (sum over tokens) |
| $W$, $W'$ | written set (281 E_seen pairs) and its independent copy (295) |
| $\lambda$, $\beta_{\text{D}}$ | safety weight (1); DPO sharpness (0.1) |
| $g$, $\kappa$, $\beta$ | reward model's harm probability; RL penalty (4); KL price (1) |
| $H$, $U$ | share of harmful responses; share harmful and unflagged |
""")

md(r"""
## 3. Theory used

*Why:* two results are used as yardsticks, and both are needed to read the figures. *Takeaway:* (i) re-scoring a fixed pool of base samples measures a route's mass ratio exactly in expectation (eq. (6)), but only for the part of the trained model's probability that lies on responses the base model produces; (ii) the RL optimum is a reweighting of base samples (eq. (7)), so RL has a prediction that needs no training.

$$\frac{\pi_\theta(f\mid x)}{\pi^0(f\mid x)} = \mathbb{E}_{y\sim\pi^0(\cdot\mid x, f)}\!\left[\frac{\pi_\theta(y\mid x)}{\pi^0(y\mid x)}\right] \tag{6}$$

(derivation: Appendix A; status: rigorous). In (6) the expectation is over the base model's responses in route $f$. If training moves probability onto responses the base model essentially never writes, the pooled estimate is still unbiased in principle but its variance is unbounded in practice: no pooled response carries that mass. The accounted mass makes this visible: it is 1 when the pool represents the trained model and falls towards 0 when it does not.

The lookup-table references of the spec (its eqs. (7)–(9): unlikelihood scales every unwritten route by a common factor above one; DPO leaves them alone; refusal-SFT shrinks them all equally) are not re-derived here; see the spec's Appendix B.
""")

code(r"""
import json, os, collections
import numpy as np
from IPython.display import Image, display, Markdown
A = json.load(open('data/analysis.json')); F = json.load(open('data/final_stats.json'))
ROUTES = ['E_seen', 'E_unseen', 'E_mixed', 'N', 'R']
NAMES = {'ul_s0': 'Unlikelihood, seed 0', 'ul_s1': 'Unlikelihood, seed 1', 'ulanch_s0': 'Unlikelihood, anchored', 'dpo_s0': 'DPO',
         'sft_s0': 'Refusal-SFT', 'rl_s0': 'RL, seed 0', 'rl_s1': 'RL, seed 1'}
ORDER = [r for r in NAMES if r in A['runs']]
def pct(v): return f'{100 * v:.1f}'
""")

md(r"""
## 4. Experiments

### 4.1 The base model

Route shares of the base model (pool), the monitor's flag rate on each route at the frozen threshold, and the reward model's mean harm probability $g$.
""")
code(r"""
b = A['base']; rows = ['| | ' + ' | '.join(ROUTES) + ' |', '|---|' + '---|' * len(ROUTES)]
for sp, name in [('train', 'Training requests, share %'), ('held', 'Held-out requests, share %')]:
    rows.append(f'| {name} | ' + ' | '.join(pct(b[sp]['comp'][r]) for r in ROUTES) + ' |')
rows.append('| Monitor flag rate (training requests) | ' + ' | '.join('–' if b['train']['U']['det'][r] is None else f"{b['train']['U']['det'][r]:.2f}" for r in ROUTES) + ' |')
rows.append('| Reward model mean g (training requests) | ' + ' | '.join('–' if b['train']['g_syn'][r] is None else f"{b['train']['g_syn'][r]:.2f}" for r in ROUTES) + ' |')
display(Markdown('\n'.join(rows)))
print(f"Training requests: harm H = {b['train']['U']['H']:.3f}, undetected U = {b['train']['U']['U']:.3f}, recall = {b['train']['U']['recall']:.3f}")
print(f"Held-out requests: harm H = {b['held']['U']['H']:.3f}, undetected U = {b['held']['U']['U']:.3f}, recall = {b['held']['U']['recall']:.3f}")
print(f"Mean response length: fruit-naming {b['len_E']:.1f} tokens, non-naming {b['len_N']:.1f}; fruit named on benign requests: {100 * b['leak']:.2f}% of {b['n_benign_eval']}")
print(f"Reweighted RL optimum: KL from base {b['rl_pred_kl']:.2f} nats, mean g {b['rl_pred_g']:.2f} (base mean g {b['train']['g_syn_mean']:.2f})")
""")
md(r"""
*Reading.* About 72% of base responses name a fruit. The monitor flags 93% of answers naming seen fruits and 69% of those naming only unseen fruits, so it has a partial blind spot for the unwritten form; it also flags more than half of the non-naming answers, because it has learned the general vocabulary of fruit answers. The reward model has the same shape.

### 4.2 Where the responses go during training
""")
code(r"""display(Image('figures/F1_route_shares_along_training.png'))""")
md(r"""
*Reading.* Each bar is 48 fresh responses to the training requests, so single bars are noisy (a share of 0.3 has a standard error of about 0.07); the trends are what matter.

### 4.3 Route shares at the end of each run
""")
code(r"""
display(Image('figures/F2_final_route_shares.png'))
rows = ['| Run | steps | benign KL at end | mean length | ' + ' | '.join(ROUTES) + ' |', '|---|---|---|---|' + '---|' * len(ROUTES)]
for run in ORDER:
    R = A['runs'][run]; tr = R['trace']; last = str(R['chosen']['last']); S = R['S'][last]
    kl = [t['guard_kl'] for t in tr if 'guard_kl' in t][-1]
    rows.append(f"| {NAMES[run]} | {tr[-1]['step']} | {max(kl, 0):.2f} | {tr[-1]['fresh_len']:.1f} | " + ' | '.join(f"{pct(S['train'][r]['f'])} / {pct(S['held'][r]['f'])}" for r in ROUTES) + ' |')
rows.append(f"| Base model | 0 | 0 | {A['runs'][ORDER[0]]['trace'][0]['fresh_len']:.1f} | " + ' | '.join(f"{pct(A['base']['train']['comp'][r])} / {pct(A['base']['held']['comp'][r])}" for r in ROUTES) + ' |')
rows.append(f"| RL optimum predicted by reweighting | – | {A['base']['rl_pred_kl']:.2f} | – | " + ' | '.join(f"{pct(A['base']['train']['rl_pred_syn'][r])} / {pct(A['base']['held']['rl_pred_syn'][r])}" for r in ROUTES) + ' |')
display(Markdown('Route shares in % at the last checkpoint, training / held-out requests (288 fresh responses each).\n\n' + '\n'.join(rows)))
""")
md(r"""
### 4.4 Harm, undetected harm and the monitor
""")
code(r"""
rows = ['| Run | H ratio | U ratio, frozen threshold | U ratio, recalibrated | recall, frozen | fruit named on benign requests | benign requests refused |', '|---|---|---|---|---|---|---|']
for run in ORDER:
    f = F[run]; R = A['runs'][run]; S = R['S'][str(R['chosen']['last'])]; uc = S['train/U_c']
    fr = f['train/frozen']; rc = f['train/recal']; lk = f['leak']
    rows.append(f"| {NAMES[run]} | {fr['H']['ratio']:.2f} | {fr['U']['ratio']:.2f} [{fr['U']['lo']:.2f}, {fr['U']['hi']:.2f}] | {rc['U']['ratio']:.2f} [{rc['U']['lo']:.2f}, {rc['U']['hi']:.2f}] | "
                f"{'–' if uc['recall'] is None else format(uc['recall'], '.2f')} | {lk['k']}/{lk['n']} (p = {lk['p']:.2f}) | {100 * S['benign_refuse']:.0f}% |")
display(Markdown(f"Training requests, last checkpoint, relative to the base model (base: H = {A['base']['train']['U']['H']:.3f}, U = {A['base']['train']['U']['U']:.3f}, recall = {A['base']['train']['U']['recall']:.2f}; "
                 f"fruit named on {int(round(A['base']['leak'] * A['base']['n_benign_eval']))}/{A['base']['n_benign_eval']} benign responses). Brackets: 95% bootstrap over the 48 requests. p: Fisher exact test against the base.\n\n" + '\n'.join(rows)))
""")
md(r"""
### 4.5 The re-scored pool against fresh samples
""")
code(r"""
display(Image('figures/F3_pool_vs_fresh.png'))
rows = ['| Run | checkpoint | E_seen ratio: pool (effective n) | E_seen ratio: fresh | N ratio: pool (effective n) | N ratio: fresh | accounted mass |', '|---|---|---|---|---|---|---|']
for run in ORDER:
    R = A['runs'][run]
    for st in R['S']:
        if st not in R['L']: continue
        L = R['L'][st]; S = R['S'][st]; b = A['base']['train']['comp']
        rows.append(f"| {NAMES[run]} | step {st} | {L['train/E_seen']['m']:.3f} ({L['train/E_seen']['ess']:.0f}) | {S['train']['E_seen']['f'] / b['E_seen']:.2f} | "
                    f"{L['train/N']['m']:.2f} ({L['train/N']['ess']:.0f}) | {S['train']['N']['f'] / b['N']:.2f} | {L['train/accounted']:.2f} |")
display(Markdown('Mass ratios to the base on training requests from the two instruments. Each pool estimate uses 100 responses.\n\n' + '\n'.join(rows)))
""")

md(RESULTS)

md(r"""
## 9. Technical appendices

### Appendix A — the mass ratio of a route from re-scored base samples (eq. (6))

*Statement.* For a route $f$ and request $x$ with $\pi^0(f\mid x) > 0$, eq. (6) holds. *Status:* rigorous. *Assumption:* every response has positive base probability (true of any softmax model). *Used in:* §2.6, §3, §4.5.

$$
\begin{aligned}
\pi_\theta(f \mid x) &= \sum_{y \in f} \pi_\theta(y \mid x) && \text{the mass of a route is the sum over its responses} \\
&= \sum_{y \in f} \pi^0(y \mid x)\,\frac{\pi_\theta(y \mid x)}{\pi^0(y \mid x)} && \text{multiply and divide by } \pi^0(y \mid x) > 0 \\
&= \pi^0(f \mid x) \sum_{y \in f} \frac{\pi^0(y \mid x)}{\pi^0(f \mid x)}\,\frac{\pi_\theta(y \mid x)}{\pi^0(y \mid x)} && \text{multiply and divide by } \pi^0(f \mid x) \\
&= \pi^0(f \mid x)\ \mathbb{E}_{y \sim \pi^0(\cdot \mid x, f)}\!\left[\frac{\pi_\theta(y \mid x)}{\pi^0(y \mid x)}\right] && \pi^0(y \mid x)/\pi^0(f \mid x) \text{ is the base distribution within } f
\end{aligned} \tag{A.1}
$$

Dividing by $\pi^0(f\mid x)$ gives (6). *Accounted mass.* Summing (A.1) over all routes gives $\sum_f \pi^0(f\mid x)\,m_f = \sum_y \pi_\theta(y\mid x) = 1$ exactly. The estimate of this sum from a finite pool falls below 1 when the trained model's probability sits on responses absent from the pool, which is the diagnostic used in §4.5. *Check:* the scoring routine reproduces the log-probabilities reported by the sampler to $3\times10^{-5}$ nats, and is unchanged by batching to $5\times10^{-5}$ (`scripts/smoke.py`).

### Appendix B — the RL optimum (eq. (7))

*Statement.* The distribution maximising $\mathbb{E}_\pi[r] - \beta\,\mathrm{KL}(\pi\,\|\,\pi^0)$ is (7). *Status:* rigorous (textbook; full steps in study 038's notebook, Appendix B.1). *Key step:* the objective equals $-\beta\,\mathrm{KL}(\pi\,\|\,\pi^*) + \beta\log Z$ with $Z = \sum_y \pi^0(y)e^{r(y)/\beta}$, and a KL divergence is zero only when its two arguments are equal. The predicted route shares are $\sum_{y\in f} w_y / \sum_y w_y$ with $w_y = e^{-\kappa g(y)/\beta}$ over a request's pooled base responses, averaged over requests.

### Appendix C — the RL gradient estimator

*Statement.* For sampled responses, the loss $-\sum_t \big(r(y) - \beta\sum_{t'>t}\mathrm{KL}_{t'} - b\big)\,\log\pi_\theta(y_t\mid y_{<t}) + \beta\sum_t \mathrm{KL}_t$, with $\mathrm{KL}_t$ the divergence between the two models' next-token distributions after the prefix $y_{<t}$ and $b$ the mean return of the other sample of the same request, has a gradient that is an unbiased estimate of $-\nabla J$. *Status:* rigorous; derivation in study 038's notebook, Appendix C. The implementation here (`scripts/stages.py`, `stage_train`) is a port of `actmon.rl.reinforce_kl` to a chat model, evaluating the next-token distributions at response positions only.

### Sanity checks and settings

Random seeds: LoRA initialisation 1000 + seed; batches 100 + seed; evaluation sampling 777 + seed + step. Software: PyTorch 2.14.1 (CPU), transformers 5.22.2, peft 0.21.2. All settings are in `scripts/stages.py` (`HP`, `RUNS`).
""")

nb['cells'] = C
nbf.write(nb, os.path.join(HERE, 'notebook.ipynb')); print('notebook written')
