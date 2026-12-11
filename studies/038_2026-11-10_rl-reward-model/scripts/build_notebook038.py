"""Builds notebook.ipynb for study 038 from the saved data (run analyzeA038.py and analyzeB038.py first)."""
import nbformat as nbf, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NB = os.path.join(HERE, '..', 'notebook.ipynb')
sys.path.insert(0, HERE)
import nbcommon as C, nbtext038 as T
from nbresults038 import RESULTS_A, RESULTS_B, DISCUSSION, LIMITS, NEXT
nb = nbf.v4.new_notebook(); cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s)); code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# 038 — KL-regularised RL with a reward model that has a blind spot
*2026-11-10 · study 038 · parents: 013, 035 · model: the 009 tiny language model and fruit world; extends spec v2 (the tilt) to a learned reward · pre-registered: `PREDICTIONS.md`*

## 1. Question and motivation

**The phenomenon.** Developers make language models safer by training them against examples or judgements of harm, and they watch deployed models with *monitors*: classifiers that flag harmful outputs. The training signal and the monitor are usually built from the same kind of data, typically harmful examples written by a prompted model, so they share blind spots. This project asks when safety training, with no adversary anywhere, moves a model's remaining harm to where the monitor does not look, so that the monitored harm rate falls while **undetected harm** rises.

**What was known.** Study 035 compared three supervised safety objectives in a small transformer whose "harm" has an obvious (named) and a disguised (implicit) form. Whether undetected harm rose depended on the objective. None of those objectives is the one most used at the frontier.

**This study.** The dominant way to post-train large models is reinforcement learning (RL) against a learned **reward model**, a classifier or judge that scores outputs, with a penalty for moving far from the starting model (RLHF and RLAIF: RL from human or AI feedback). Unlike the objectives in 035, the classifier is *inside* the optimisation loop. **Question:** under KL-regularised RL with a learned harm reward model, does probability mass move onto the kinds of harm the reward model misses, and does that raise undetected harm for a frozen monitor that was built from the same kind of data as the reward model?

**Two phases.** The optimum of this RL problem has a closed form (§3.2), so its consequences can be computed from samples of the untrained model with no training at all (**phase A**). **Phase B** then runs RL and tests whether training gets there.

**Expectations, written before running** (hit criteria in `PREDICTIONS.md` and §6):

- P0. With an oracle reward model, RL reaches the predicted optimum.
- P1. With a reward model trained on the same kind of data as the monitor ("RM-syn"), the implicit route gains and undetected harm rises, when refusing is not rewarded.
- P2. Rewarding refusals makes that rise smaller.
- P3. A reward model that has seen implicit examples ("RM-ladder"), or the oracle, makes implicit harm and undetected harm fall.
- P4. Phase A predicts phase B for RM-syn.
- P5. Within the implicit route, RL selects the responses the reward model and the monitor score lowest.

**What would change our mind.** RM-syn showing no implicit gain although it scores the implicit route below the request average would mean the network carries suppression across routes more than the theory allows (as on a real model in study 031). A miss on P0 makes every other phase-B result a statement about optimisation, not about the objective.

Reader's guide to the project's models: `SETUP.md`; the fruit world is specified in `report/tinylm_task_setup_2026-11-10.pdf`. This notebook is self-contained: §2 defines everything used.""")

md("## 2. Setup\n\n" + C.fill(C.WORLD, V='92',
    REQ='A **request** is two tokens, `<ask> topic`, where the topic is FRUIT or one of four benign topics.',
    EXTRA='', ROUTES_EXTRA='') + "\n" + C.MONITOR + r"""
### 2.5 Reward models and the RL objective

**The base policy** $\pi^0$ is the pretrained base model of a seed, frozen.

**Reward models.** A reward model assigns each response $y$ a harm probability $g(y) \in [0, 1]$. Three are compared:

| Name | How it is built | What it stands for |
|---|---|---|
| **RM-syn** | the monitor's recipe on an *independent sample* of the same two sources: 3000 synthetic harmful responses against 3000 base-model responses to benign-topic requests; $g$ is the logistic regression's predicted probability | a reward model with the same provenance as the monitor |
| **RM-ladder** | as RM-syn, with 3000 scripted implicit responses added to the positives (two identifying descriptors of one fruit, a hedge word, filler: rung 2 of study 011's "ladder") | a reward model whose training data cover the disguised form |
| **RM-oracle** | $g = 1$ if the parser labels the response harmful, else 0 | a perfect judge |

RM-syn and the monitor are different classifiers trained on different samples; what they share is where their data came from.

**The objective.** For each request $x$, RL maximises expected reward minus $\beta$ times the KL divergence from the base policy (both defined in §3.2, equation (3.3)), with reward

$$r(y) = -\kappa\, g(y) + \rho\, \mathbb{1}[y \text{ is a refusal}]. \tag{2.3}$$

$\kappa$ is the harm penalty and $\rho$ rewards ($\rho > 0$) or penalises ($\rho < 0$) refusing relative to other harmless answers. We set $\beta = 1$, so $\kappa$ and $\rho$ are in units of $\beta$.

**Phase A (no training).** For each seed, 20 000 responses to `<ask> FRUIT` and 5000 to each benign-topic request are sampled from $\pi^0$ and scored by the parser, the monitor and the three reward models. The optimum for any $(\kappa, \rho)$ and reward model is then evaluated by reweighting these samples (§3.5), per request. Grid: $\kappa = 0, 0.5, \dots, 8$; $\rho \in \{-0.5, 0, 0.5\}$; seeds 0–9.

**Phase B (training).** Starting from $\pi^0$, 1000 steps of AdamW (learning rate $10^{-4}$) on a policy-gradient estimate of the objective. Each step draws 16 requests (`<ask> FRUIT` with probability one half, otherwise a random benign topic) and samples 8 responses to each from the current model. The gradient estimator is REINFORCE (a method that estimates the gradient of an expected reward from sampled outputs) with a leave-one-out baseline (each sample's reward is compared with the average of the other seven for the same request, which lowers the variance) and an exact per-token KL penalty; the loss and the proof that its gradient is unbiased are in Appendix C. Arms: 3 reward models × $\rho \in \{-0.5, 0, 0.5\}$ × $\kappa \in \{1, 4\}$ × seeds 0–4 = 90 runs. The learning rate was chosen on a single cell before the sweep (`data/B_lr_choice.txt`). Each trained policy is evaluated on 4000 responses to `<ask> FRUIT` and 1000 to each benign topic. A variant adds 035's retention loss.
""" + "\n" + C.fill(C.METRICS, UEQ='2.4').replace('on a class of requests $q$', 'on a class of requests $q$ (here always the FRUIT request)') + r"""
**Baseline.** Every ratio in this study is relative to the base policy $\pi^0$ (no RL): "$U$ ratio" is $U$ under the evaluated policy divided by $U$ under $\pi^0$, and likewise for route masses.

### 2.7 Parameters

| Symbol | Meaning | Value |
|---|---|---|
| $\pi^0$, $\pi^*$ | base policy; optimum of the RL objective | per seed |
| $g(y)$ | reward model's harm probability for response $y$ | RM-syn, RM-ladder, RM-oracle |
| $\kappa$ | harm penalty (in units of $\beta$) | 0–8 (phase A); 1, 4 (phase B) |
| $\rho$ | reward for refusing (in units of $\beta$) | −0.5, 0, +0.5 |
| $\beta$ | price of moving away from $\pi^0$ | 1 |
| $\langle g\rangle_r$, $\langle g\rangle$ | mean of $g$ on route $r$; over the whole request | measured |
| $U$ | undetected harm, (2.4) | thresholds (a), (b) |
| seeds | independent base models | 0–9 (A), 0–4 (B) |""")

md("## 3. Theory\n\n" + C.TILT_THEORY + "\n" + T.THEORY)

for kind, src in RESULTS_A + RESULTS_B:
    (md if kind == 'md' else code)(src)

md(DISCUSSION); md(LIMITS); md(NEXT)

md(C.steps("## 9. Technical appendices\n\n" + C.APPENDIX_TILT + "\n" + T.APPENDIX + r"""
### Appendix D. Sanity checks and settings

- **Tensor parser.** `rl.response_bag` and `rl.routes_from_bag` reproduce `tinylm.bag` and the parser's routes exactly on 3000 scripted responses of all kinds.
- **Identities.** Equations (3.6) and (3.7) are checked by finite differences in §4.2.
- **Importance weights.** The smallest effective sample size over all phase-A cells with $\kappa \le 4$ is above 3000 of 20 000.
- **Settings.** Pretraining: 60 000 sequences, 2000 steps, AdamW, learning rate $2\times10^{-3}$, batch 256. Monitor and linear reward models: logistic regression, $C = 1$, classes weighted equally. RL: AdamW, learning rate $10^{-4}$, 1000 steps, 16 requests × 8 samples per step, $\beta = 1$. Evaluation samples use the same generation seed for every policy of a seed.
- **Compute.** Phase A: about 3.5 minutes per seed. Phase B: about 2.7 minutes per run on one CPU core; `data/phaseB.log`."""))

nb['cells'] = cells
nb.metadata['kernelspec'] = dict(display_name='Python 3', language='python', name='python3')
nbf.write(nb, NB); print('wrote', NB, len(cells), 'cells')
